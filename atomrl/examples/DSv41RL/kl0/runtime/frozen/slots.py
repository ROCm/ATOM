# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""A fused MoE whose routed experts carry LoRA adapters (DeepSeek-V4.1's
`attach_routed_expert_lora`), run around them.

aiter's fused kernels apply the SwiGLU inside stage 1, and gate_up's delta has
to land before it. So a layer whose adapters a sync has written runs aiter's
pieces itself: the sort and the MXFP8 quant of x as `fused_moe` runs them,
stage 1 split over K -- which writes the pre-activation gate/up to a buffer
before its activation kernel and hands it to ``pre_act_hook`` (a local aiter
patch, `moe_kernels`; one that sets ``PRE_ACT_WITHOUT_SPLIT_K`` writes it from
an unsplit GEMM, without split-K's atomic bf16 adds) -- and the stage 2 that
reads that intermediate. In the hook, per sorted
block of one expert e (`expand`, `shrink`):

    gate_up[t, k] += (scale * x_t A) B_e      A the layer's, B_e expert e's
    u[t, k]        = w[t, k] * act(gate_up[t, k]) A'_e

act the clamped SwiGLU, w the routing weight stage 2 applies. Once stage 2 has
summed the routes, ``out += scale * (sum_k u[t, k]) B'``: down's B is the
layer's, so it is applied once per token. Like the base output it is added to,
the result is this rank's experts' part, which the caller's all-reduce sums.

Built for the configuration V4.1 runs: MXFP4 weights preshuffled with gate and
up interleaved, MXFP8 activations, SwiGLU, no padding.
"""

import functools
import importlib.util
import inspect
import os

import torch

# import kept as in the measured runs (F401)
from atom.utils import envs  # noqa: F401

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - no Triton: the references only
    triton = None

# sorted_token_ids pack (slot << 24) | token; a padded row is (topk << 24) | M
_TOKEN_BITS = 24
_INTERLEAVE = 16


# A copy of aiter/ops/flydsl/moe_kernels.py whose flydsl_moe_stage1 takes
# pre_act_hook, for an aiter that does not.
PATCHED_MOE_KERNELS_ENV = "ATOM_AITER_FLYDSL_MOE_KERNELS"


def _takes_hook(module) -> bool:
    stage1 = getattr(module, "flydsl_moe_stage1", None)
    return stage1 is not None and "pre_act_hook" in inspect.signature(stage1).parameters


@functools.cache
def moe_kernels():
    """aiter's FlyDSL MoE kernels with ``flydsl_moe_stage1(pre_act_hook=...)``:
    the installed module if it has the hook, else the copy
    ``ATOM_AITER_FLYDSL_MOE_KERNELS`` names, loaded beside it in aiter's package
    (so its imports resolve; the installed one stays what everything else
    runs), else None."""
    from aiter.ops.flydsl import moe_kernels as installed

    if _takes_hook(installed):
        return installed
    path = os.environ.get(PATCHED_MOE_KERNELS_ENV)
    if not path:
        return None
    spec = importlib.util.spec_from_file_location(
        "aiter.ops.flydsl._moe_kernels_pre_act", path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module if _takes_hook(module) else None


def unsupported_reason() -> str | None:
    """Why this process cannot run adapted MoE layers, or None."""
    if triton is None:
        return "Triton is not installed"
    try:
        kernels = moe_kernels()
    except ImportError as e:  # pragma: no cover - environment
        return f"aiter's FlyDSL MoE kernels are not importable: {e}"
    if kernels is None:
        return (
            f"an aiter flydsl_moe_stage1 that takes pre_act_hook (or "
            f"{PATCHED_MOE_KERNELS_ENV} naming a patched moe_kernels.py)"
        )
    return None


def routed_lora_active(experts) -> bool:
    """Whether ``experts`` carry routed-expert adapters a sync has written
    nonzero (``routed_lora_activity``), which their MoE must then run here."""
    activity = getattr(experts, "routed_lora_activity", None)
    return activity is not None and activity.active


def _rows(sorted_ids, sorted_expert_ids, num_valid, tokens, block_m):
    """(token, slot, expert) of every valid sorted row, by the sort's packing."""
    n = int(num_valid.flatten()[0])
    ids = sorted_ids[:n].long()
    experts = sorted_expert_ids.long().repeat_interleave(block_m)[:n]
    token, slot = ids & ((1 << _TOKEN_BITS) - 1), ids >> _TOKEN_BITS
    keep = token < tokens
    return token[keep], slot[keep], experts[keep], keep


def gate_up_columns(inter: int, interleaved: bool, device=None):
    """The columns of a pre-activation row [2 * inter] holding gate and up."""
    k = torch.arange(inter, device=device)
    if not interleaved:
        return k, inter + k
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
    interleaved,
):
    """`shrink` in torch: u [M, topk, R] = w * act(h[token, slot]) @ a[expert]ᵀ."""
    token, slot, expert, keep = _rows(
        sorted_ids, sorted_expert_ids, num_valid, h.shape[0], block_m
    )
    inter = a.shape[-1]
    gate_cols, up_cols = gate_up_columns(inter, interleaved, h.device)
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
        INTERLEAVED: tl.constexpr,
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
            if INTERLEAVED:
                gate_col = (k // 16) * 32 + k % 16
                up_col = gate_col + 16
            else:
                gate_col = k
                up_col = INTER + k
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
    interleaved,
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
            interleaved,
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
        INTERLEAVED=interleaved,
    )


def block_m_for(tokens: int) -> int:
    """The sort's block, which stage 1's and stage 2's M tiles take too."""
    return 32 if tokens <= 2048 else 64


def fused_moe_with_adapters(
    experts,
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    expert_mask,
    num_local_tokens,
    swiglu_limit: float,
    interleaved: bool,
    hidden_pad: int = 0,
    intermediate_pad: int = 0,
    adapters: bool = True,
) -> torch.Tensor:
    """``experts``' routed output for ``x`` [M, dim] with their adapters, this
    rank's part: what `fused_moe` returns for the base, plus the deltas.
    ``adapters=False``: the base alone, stage 1 unsplit with its own activation
    (`fused_moe_deterministic`).
    ``hidden_pad`` / ``intermediate_pad``: the weights' padding past the model's
    widths (a TP cut's intermediate rounds up to the quant method's alignment),
    which the stages skip as `fused_moe` has them do."""
    from aiter import fused_dynamic_mxfp8_quant_moe_sort
    from aiter.fused_moe import moe_sorting

    kernels = moe_kernels()
    tokens, topk = topk_ids.shape
    dim = x.shape[1]
    w1, w2 = experts.w13_weight, experts.w2_weight
    # ATOM_DETERMINISTIC: stage 2 sums a token's routes without atomics; at
    # level 2 the tiles and the adapters' GEMMs do not follow the batch either.
    assert not adapters, "Only frozen base experts"
    deterministic = 2
    block_m = 32 if deterministic >= 2 else block_m_for(tokens)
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
    if adapters:
        scale = experts.lora_scale
        rank = experts.lora_gate_up_A.weight.shape[0]
        if deterministic >= 2:
            # unreachable: adapters is asserted False above (F821)
            t = bf16_mm(x, experts.lora_gate_up_A.weight) * scale  # noqa: F821
        else:
            t = (x @ experts.lora_gate_up_A.weight.t()) * scale
        u = torch.zeros(tokens, topk, rank, dtype=torch.float32, device=x.device)

    def adapters_hook(h):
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
            swiglu_limit,
            interleaved,
        )

    a2, a2_scale = kernels.flydsl_moe_stage1(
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
        k_batch=(
            2
            if adapters and not getattr(kernels, "PRE_ACT_WITHOUT_SPLIT_K", False)
            else 1
        ),
        gate_mode="interleave" if interleaved else "separated",
        swiglu_limit=swiglu_limit,
        **({"pre_act_hook": adapters_hook} if adapters else {}),
        model_dim_pad=hidden_pad,
        inter_dim_pad=intermediate_pad,
    )
    out = x.new_full((tokens, topk, dim), float("nan"))
    kernels.flydsl_moe_stage2(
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
        mode="reduce",
        return_per_slot=True,
        w2_scale=experts.w2_weight_scale,
        a2_scale=a2_scale,
        sorted_weights=sorted_w,
        sort_block_m=block_m,
        model_dim_pad=hidden_pad,
        inter_dim_pad=intermediate_pad,
        **(
            {"expert_mask": expert_mask, "topk_ids": topk_ids.to(torch.int32)}
            if deterministic and expert_mask is not None
            else {}
        ),
    )
    if not adapters:
        return out
    routes = u.sum(1).to(out.dtype)
    if deterministic >= 2:
        # unreachable: adapters is asserted False above (F821)
        out.add_(bf16_mm(routes, experts.lora_down_B.weight), alpha=scale)  # noqa: F821
    else:
        out.addmm_(routes, experts.lora_down_B.weight.t(), alpha=scale)
    return out


def fused_moe_deterministic(experts, x, topk_weights, topk_ids, **kwargs):
    """``experts``' routed output for ``x`` without adapters through the same
    FlyDSL stages, for ATOM_DETERMINISTIC where aiter's
    ``fused_moe(deterministic=True)`` refuses (expert-parallel masking): stage 2
    reduces a token's routes with the EP mask fused in, and its tiles do not
    follow the batch at level 2."""
    return fused_moe_with_adapters(
        experts, x, topk_weights, topk_ids, adapters=False, **kwargs
    )
