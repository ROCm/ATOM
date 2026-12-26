# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""A fused MoE whose routed experts carry LoRA adapters (DeepSeek-V4.1's
`attach_routed_expert_lora`), run around them.

aiter's fused kernels apply the SwiGLU inside stage 1, and gate_up's delta has
to land before it. So a layer that carries adapters runs aiter's
pieces itself: the sort and the MXFP8 quant of x as `fused_moe` runs them,
stage 1 split over K -- which writes the pre-activation gate/up to a buffer
before its activation kernel and hands it to ``pre_act_hook`` (ROCm/aiter#10291)
-- and the stage 2 that reads that intermediate. In the hook, per sorted
block of one expert e (`expand`, `shrink`):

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

import math
from functools import partial

import torch

from atom.utils.forward_context import pass_scheduled_tokens_gpu

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - no Triton: the references only
    triton = None

# The ranks `expand` and `shrink` tile (a Triton dot needs a power of two >= 16)
RANKS = (16, 32, 64, 128)
# sorted_token_ids pack (slot << 24) | token; a padded row is (topk << 24) | M
_TOKEN_BITS = 24
_INTERLEAVE = 16


def unsupported_reason(rank: int) -> str | None:
    """Why this process cannot run routed-expert adapters of ``rank``, or None."""
    from aiter.jit.utils.chip_info import get_gfx_runtime

    if triton is None:
        return "Triton is not installed"
    if get_gfx_runtime() != "gfx950":
        return f"it runs on gfx950 only, not on {get_gfx_runtime()}"
    if rank not in RANKS:
        return f"its kernels take ranks {RANKS}, not {rank}"
    return None


def unsupported_experts(experts, config) -> str | None:
    """Why ``experts`` (a built `FusedMoE`) cannot run adapted under ``config``,
    or None. Only the path `fused_moe_with_adapters` replaces applies them, on
    rows no other rank sent, and an adapter slot is an expert's place at load.
    Split-K's activation kernel writes stage 2's FP8 rows from interleaved
    gate/up only, and its scales by a row stride that holds at multiples of 256
    columns only."""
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
    if width % 256:
        return (
            f"a rank's {width} intermediate columns are not a multiple of 256; "
            f"with --enable-expert-parallel a rank holds its experts whole"
        )
    return None


def _rows(sorted_ids, sorted_expert_ids, num_valid, tokens, block_m):
    """(token, slot, expert) of every valid sorted row, by the sort's packing."""
    n = int(num_valid.flatten()[0])
    ids = sorted_ids[:n].long()
    experts = sorted_expert_ids.long().repeat_interleave(block_m)[:n]
    token, slot = ids & ((1 << _TOKEN_BITS) - 1), ids >> _TOKEN_BITS
    keep = token < tokens
    return token[keep], slot[keep], experts[keep], keep


def gate_up_columns(inter: int, device=None):
    """The columns of a pre-activation row [2 * inter] holding gate and up."""
    k = torch.arange(inter, device=device)
    gate = (k // _INTERLEAVE) * 2 * _INTERLEAVE + k % _INTERLEAVE
    return gate, gate + _INTERLEAVE


def swiglu(gate, up, limit):
    gate = gate.float().clamp(max=limit)
    up = up.float().clamp(-limit, limit)
    return torch.nn.functional.silu(gate) * up


def expand_reference(t, sorted_ids, sorted_expert_ids, num_valid, b, h, block_m):
    """`expand` in torch: h [M, topk, N] += t[token] @ b[expert]ᵀ per sorted row."""
    token, slot, expert, _ = _rows(
        sorted_ids, sorted_expert_ids, num_valid, h.shape[0], block_m
    )
    delta = torch.einsum("pr,pnr->pn", t[token].float(), b[expert].float())
    h[token, slot] = (h[token, slot].float() + delta).to(h.dtype)


def shrink_reference(
    h,
    sorted_ids,
    sorted_expert_ids,
    num_valid,
    weights,
    a,
    u,
    block_m,
    limit,
):
    """`shrink` in torch: u [M, topk, R] = w * act(h[token, slot]) @ a[expert]ᵀ."""
    token, slot, expert, keep = _rows(
        sorted_ids, sorted_expert_ids, num_valid, h.shape[0], block_m
    )
    inter = a.shape[-1]
    gate_cols, up_cols = gate_up_columns(inter, h.device)
    rows = h[token, slot]
    act = swiglu(rows[:, gate_cols], rows[:, up_cols], limit).to(torch.bfloat16)
    w = weights[: keep.numel()][keep].float()
    u[token, slot] = (
        torch.einsum("pk,prk->pr", act.float(), a[expert].float()) * w[:, None]
    )


if triton is not None:

    @triton.jit
    def _expand_kernel(
        t_ptr,
        ids_ptr,
        eids_ptr,
        nvalid_ptr,
        b_ptr,
        h_ptr,
        M,
        TOPK,
        N: tl.constexpr,
        R: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
    ):
        blk, nb = tl.program_id(0), tl.program_id(1)
        if blk * BM >= tl.load(nvalid_ptr):
            return
        e = tl.load(eids_ptr + blk).to(tl.int64)
        ids = tl.load(ids_ptr + blk * BM + tl.arange(0, BM))
        token, slot = ids & 0xFFFFFF, ids >> 24
        live = token < M
        r = tl.arange(0, R)
        t = tl.load(
            t_ptr + token[:, None].to(tl.int64) * R + r[None, :],
            mask=live[:, None],
            other=0.0,
        )
        cols = nb * BN + tl.arange(0, BN)
        b = tl.load(b_ptr + e * N * R + cols[:, None] * R + r[None, :])
        delta = tl.dot(t, tl.trans(b))
        row = token.to(tl.int64) * TOPK + slot
        ptr = h_ptr + row[:, None] * N + cols[None, :]
        h = tl.load(ptr, mask=live[:, None], other=0.0)
        tl.store(ptr, (h.to(tl.float32) + delta).to(tl.bfloat16), mask=live[:, None])

    @triton.jit
    def _shrink_kernel(
        h_ptr,
        ids_ptr,
        eids_ptr,
        nvalid_ptr,
        w_ptr,
        a_ptr,
        u_ptr,
        M,
        TOPK,
        LIMIT,
        INTER: tl.constexpr,
        R: tl.constexpr,
        BM: tl.constexpr,
        BK: tl.constexpr,
    ):
        blk = tl.program_id(0)
        if blk * BM >= tl.load(nvalid_ptr):
            return
        e = tl.load(eids_ptr + blk).to(tl.int64)
        offs = blk * BM + tl.arange(0, BM)
        ids = tl.load(ids_ptr + offs)
        token, slot = ids & 0xFFFFFF, ids >> 24
        live = token < M
        row = token.to(tl.int64) * TOPK + slot
        r = tl.arange(0, R)
        acc = tl.zeros((BM, R), dtype=tl.float32)
        for k0 in range(0, INTER, BK):
            k = k0 + tl.arange(0, BK)
            gate_col = (k // 16) * 32 + k % 16
            up_col = gate_col + 16
            base = h_ptr + row[:, None] * (2 * INTER)
            g = tl.load(base + gate_col[None, :], mask=live[:, None], other=0.0).to(
                tl.float32
            )
            u = tl.load(base + up_col[None, :], mask=live[:, None], other=0.0).to(
                tl.float32
            )
            g = tl.minimum(g, LIMIT)
            u = tl.minimum(tl.maximum(u, -LIMIT), LIMIT)
            act = (g / (1.0 + tl.exp(-g)) * u).to(tl.bfloat16)
            a = tl.load(a_ptr + e * R * INTER + r[:, None] * INTER + k[None, :])
            acc += tl.dot(act, tl.trans(a))
        w = tl.load(w_ptr + offs, mask=live, other=0.0)
        tl.store(
            u_ptr + row[:, None] * R + r[None, :], acc * w[:, None], mask=live[:, None]
        )


def expand(t, sorted_ids, sorted_expert_ids, num_valid, b, h, block_m):
    """h [M, topk, N] += t[token] @ b[expert]ᵀ for every valid sorted row, in place."""
    if not h.is_cuda or triton is None:
        return expand_reference(
            t, sorted_ids, sorted_expert_ids, num_valid, b, h, block_m
        )
    n, rank = b.shape[1], b.shape[2]
    grid = (sorted_expert_ids.numel(), n // 128)
    _expand_kernel[grid](
        t,
        sorted_ids,
        sorted_expert_ids,
        num_valid,
        b,
        h,
        h.shape[0],
        h.shape[1],
        N=n,
        R=rank,
        BM=block_m,
        BN=128,
    )


def shrink(
    h,
    sorted_ids,
    sorted_expert_ids,
    num_valid,
    weights,
    a,
    u,
    block_m,
    limit,
):
    """u [M, topk, R] = w * act(h[token, slot]) @ a[expert]ᵀ for every valid
    sorted row; rows of no route here stay as they were (zero)."""
    if not h.is_cuda or triton is None:
        return shrink_reference(
            h,
            sorted_ids,
            sorted_expert_ids,
            num_valid,
            weights,
            a,
            u,
            block_m,
            limit,
        )
    rank, inter = a.shape[1], a.shape[2]
    _shrink_kernel[(sorted_expert_ids.numel(),)](
        h,
        sorted_ids,
        sorted_expert_ids,
        num_valid,
        weights,
        a,
        u,
        h.shape[0],
        h.shape[1],
        float(limit),
        INTER=inter,
        R=rank,
        BM=block_m,
        BK=128,
    )


def block_m_for(tokens: int) -> int:
    """The sort's block, which stage 1's and stage 2's M tiles take too."""
    return 32 if tokens <= 2048 else 64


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
    which the stages skip as `fused_moe` has them do."""
    from aiter import fused_dynamic_mxfp8_quant_moe_sort
    from aiter.fused_moe import moe_sorting
    from aiter.ops.flydsl.moe_kernels import flydsl_moe_stage1, flydsl_moe_stage2

    tokens, topk = topk_ids.shape
    dim = x.shape[1]
    w1, w2 = experts.w13_weight, experts.w2_weight
    block_m = block_m_for(tokens)
    sorted_ids, sorted_w, sorted_eids, num_valid, out = moe_sorting(
        topk_ids,
        topk_weights,
        experts.global_num_experts,
        dim,
        x.dtype,
        block_m,
        expert_mask,
        num_local_tokens,
    )
    a1, a1_scale = fused_dynamic_mxfp8_quant_moe_sort(
        x,
        sorted_ids=sorted_ids,
        num_valid_ids=num_valid,
        token_num=tokens,
        topk=topk,
        block_size=block_m,
        num_rows=num_local_tokens,
        sorted_weights=sorted_w,
    )
    scale = experts.lora_scale
    rank = experts.lora_gate_up_A.weight.shape[0]
    t = (x @ experts.lora_gate_up_A.weight.t()) * scale
    u = torch.zeros(tokens, topk, rank, dtype=torch.float32, device=x.device)

    def hook(h):
        expand(
            t,
            sorted_ids,
            sorted_eids,
            num_valid,
            experts.lora_gate_up_B.weight,
            h,
            block_m,
        )
        shrink(
            h,
            sorted_ids,
            sorted_eids,
            num_valid,
            sorted_w,
            experts.lora_down_A.weight,
            u,
            block_m,
            swiglu_limit or math.inf,  # 0 is no clamp, as stage 1 reads it
        )

    a2, a2_scale = flydsl_moe_stage1(
        a1,
        w1,
        sorted_ids,
        sorted_eids,
        num_valid,
        topk=topk,
        tile_m=block_m,
        tile_n=128,
        tile_k=256,
        a_dtype="fp8",
        b_dtype="fp4",
        out_dtype="fp8",
        act="silu",
        w1_scale=experts.w13_weight_scale,
        a1_scale=a1_scale,
        k_batch=2,
        gate_mode="interleave",
        swiglu_limit=swiglu_limit,
        pre_act_hook=hook,
        model_dim_pad=hidden_pad,
        inter_dim_pad=intermediate_pad,
    )
    flydsl_moe_stage2(
        a2.view(tokens, topk, -1),
        w2,
        sorted_ids,
        sorted_eids,
        num_valid,
        out,
        topk,
        tile_m=block_m,
        tile_n=256,
        tile_k=256,
        a_dtype="fp8",
        b_dtype="fp4",
        out_dtype="bf16",
        mode="atomic",
        w2_scale=experts.w2_weight_scale,
        a2_scale=a2_scale,
        sorted_weights=sorted_w,
        sort_block_m=block_m,
        model_dim_pad=hidden_pad,
        inter_dim_pad=intermediate_pad,
    )
    out.addmm_(u.sum(1).to(out.dtype), experts.lora_down_B.weight.t(), alpha=scale)
    return out
