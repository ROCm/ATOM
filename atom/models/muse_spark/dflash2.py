# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors
"""Muse-Spark-Open DFlash2 draft: the SpecForge/SGLang DFlash2 speculator.

`RadixArk/Muse-Spark-Open-DFlash2` is a SpecForge DFlash2 checkpoint: 5
Qwen3-style GQA layers tapping the target's hidden states at
``target_layer_ids``, each sublayer wrapped by a two-tap grouped dynamic
convolution (``attention_conv`` / ``mlp_conv``), and a block sampled by a
low-rank ``candidate_selector`` walk over the target LM head's top-k rather
than a Markov head. The fusion width is ``len(target_layer_ids)`` (5), not
the config's ``num_target_layers`` (the target's depth). ``embed_tokens`` and
``lm_head`` are shared from the target.

Each layer attends non-causally over the cached context K/V followed by the
block's own K/V, with q/k RMS-normed per head BEFORE rope. The norms run here,
not in ``Attention``, whose non-fused path ropes first. ``k_norm`` is row-wise,
so the context half can be normed when it is cached and the block half in the
block pass.

The block pass writes with ``aiter.reshape_and_cache_flash``. On gfx1250 the
window walk uses each query's position for the left edge of its window. Other
GPUs keep the folded ``unified_attention`` read: one ``qlen == 1`` row per
request carrying all ``T * G`` queries, so they share the last row's left
edge. Both reads admit the whole 8-row block. With a 2048-token window and a
long prefix, row 0 sees 2047 prefix keys on gfx1250 and 2040 after folding.

The draft stays out of the DCP group: it is plain TP and needs no LSE merge.
It still rides the target's block ids, and under DCP one id addresses
``block_size * dcp`` global positions, so its pool is entry-granular
(``blocks_per_entry = dcp``, read through ``MhaKvPool.fa_views``) and every slot
and block table addressing it is in that unit.

The checkpoint ships no KV scales, so ``kv_pool_spec`` declares a shared
per-tensor scale of 1.0. Over an fp8 pool the gfx1250 window walk converts
K/V to the query's bf16 dtype before the dot products.
"""

import logging
from typing import ClassVar

import aiter
import torch
import triton
import triton.language as tl
from aiter.dist.parallel_state import get_tp_group
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.rotary_embedding import get_rope
from aiter.tuned_gemm import tgemm
from torch import nn

from atom.config import envs
from atom.model_loader.weight_names import WeightsMapper
from atom.model_ops.attentions.dspark_block_attn import (
    DSparkGQABlockAttention,
    DSparkGQAWindowWalkAttention,
)
from atom.model_ops.layernorm import DualRMSNorm, RMSNorm
from atom.model_ops.linear import (
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from atom.models.dspark_draft import (
    AllocationCap,
    DSparkDraftModel,
    DSparkGQADecoderLayer,
    KVCacheBinding,
    draft_quant_config,
    draft_rope_kwargs,
    linear_out,
)
from atom.models.muse_spark import draft_topk
from atom.models.muse_spark.dflash2_block_meta import (
    next_pow2,
    stage_block_fused_kernel,
)
from atom.models.muse_spark.draft_walk import (
    candidate_walk,
    candidate_walk_sampled,
    philox_uniform,
)
from atom.models.qwen3 import Qwen3MLP
from atom.sampling_params import SAMPLER_EPS
from atom.spec_decode.draft_kv import DraftKvPoolSpec, draft_kv_dtype
from atom.utils.forward_context import get_forward_context

logger = logging.getLogger("atom")


def _head_dim(config) -> int:
    return getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)


@triton.jit
def _two_tap_kernel(
    Hidden,
    Delta,
    Base,
    Out,
    LENGTH: tl.constexpr,
    WIDTH: tl.constexpr,
    CHANNELS: tl.constexpr,
    GROUP: tl.constexpr,
    H_BATCH: tl.constexpr,
    H_TIME: tl.constexpr,
    H_CHANNEL: tl.constexpr,
    D_BATCH: tl.constexpr,
    D_TIME: tl.constexpr,
    D_TAP: tl.constexpr,
    D_GROUP: tl.constexpr,
    W_TAP: tl.constexpr,
    W_CHANNEL: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(1)
    step = row % LENGTH
    channel = tl.program_id(0) * TILE + tl.arange(0, TILE)
    active = channel < CHANNELS
    hidden = Hidden + (row // LENGTH) * H_BATCH + step * H_TIME + channel * H_CHANNEL
    delta = (
        Delta + (row // LENGTH) * D_BATCH + step * D_TIME + (channel // GROUP) * D_GROUP
    )
    base = Base + channel * W_CHANNEL

    x0 = tl.load(hidden, mask=active, other=0).to(tl.float32)
    has_previous = step % WIDTH != 0
    previous = hidden - tl.where(has_previous, H_TIME, 0)
    x1 = tl.where(
        has_previous, tl.load(previous, mask=active, other=0).to(tl.float32), 0.0
    )
    w0 = tl.load(base, mask=active, other=0).to(tl.float32)
    w1 = tl.load(base + W_TAP, mask=active, other=0).to(tl.float32)
    d0 = tl.load(delta, mask=active, other=0).to(tl.float32)
    d1 = tl.load(delta + D_TAP, mask=active, other=0).to(tl.float32)
    # Match the BF16 rounding of the original add, two multiplies and final add.
    c0 = (w0 + d0).to(tl.bfloat16).to(tl.float32)
    c1 = (w1 + d1).to(tl.bfloat16).to(tl.float32)
    v0 = (c0 * x0).to(tl.bfloat16).to(tl.float32)
    v1 = (c1 * x1).to(tl.bfloat16).to(tl.float32)
    tl.store(Out + row * CHANNELS + channel, (v0 + v1).to(tl.bfloat16), mask=active)


def two_tap_conv(hidden, delta, base, block_width, group_size):
    """Convolve the chosen side. Delta may be a strided view of a joint projection."""
    batch, length, channels = hidden.shape
    out = torch.empty(
        (batch, length, channels), dtype=hidden.dtype, device=hidden.device
    )
    tile = 256
    grid = (triton.cdiv(channels, tile), batch * length)
    _two_tap_kernel[grid](
        hidden,
        delta,
        base,
        out,
        length,
        block_width,
        channels,
        group_size,
        *hidden.stride(),
        *delta.stride(),
        *base.stride(),
        TILE=tile,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out


@triton.jit
def _conv_finish_add_rmsnorm_kernel(
    Hidden,
    Delta,
    Base,
    Residual,
    Weight,
    Out,
    ResidualOut,
    LENGTH: tl.constexpr,
    WIDTH: tl.constexpr,
    CHANNELS: tl.constexpr,
    GROUP: tl.constexpr,
    H_BATCH: tl.constexpr,
    H_TIME: tl.constexpr,
    H_CHANNEL: tl.constexpr,
    D_BATCH: tl.constexpr,
    D_TIME: tl.constexpr,
    D_TAP: tl.constexpr,
    D_GROUP: tl.constexpr,
    W_TAP: tl.constexpr,
    W_CHANNEL: tl.constexpr,
    R_ROW: tl.constexpr,
    W_ROW: tl.constexpr,
    eps,
    BLOCK: tl.constexpr,
):
    """Fused conv.finish (side=1 two-tap) + residual add + RMSNorm.

    One program per row.  The conv taps and their BF16 rounding points are
    identical to ``_two_tap_kernel``; the residual add is the FP32 sum of the
    BF16 conv output and the BF16 residual, stored BF16, and the variance is
    taken over that unrounded FP32 sum (aiter ``add_rmsnorm`` semantics).
    """
    row = tl.program_id(0)
    step = row % LENGTH
    channel = tl.arange(0, BLOCK)
    active = channel < CHANNELS

    hidden = Hidden + (row // LENGTH) * H_BATCH + step * H_TIME + channel * H_CHANNEL
    delta = (
        Delta + (row // LENGTH) * D_BATCH + step * D_TIME + (channel // GROUP) * D_GROUP
    )
    base = Base + channel * W_CHANNEL

    x0 = tl.load(hidden, mask=active, other=0.0).to(tl.float32)
    has_previous = step % WIDTH != 0
    previous = hidden - tl.where(has_previous, H_TIME, 0)
    x1 = tl.where(
        has_previous,
        tl.load(previous, mask=active, other=0.0).to(tl.float32),
        0.0,
    )
    w0 = tl.load(base, mask=active, other=0.0).to(tl.float32)
    w1 = tl.load(base + W_TAP, mask=active, other=0.0).to(tl.float32)
    d0 = tl.load(delta, mask=active, other=0.0).to(tl.float32)
    d1 = tl.load(delta + D_TAP, mask=active, other=0.0).to(tl.float32)
    # Match the BF16 rounding of the original add, two multiplies and final add.
    c0 = (w0 + d0).to(tl.bfloat16).to(tl.float32)
    c1 = (w1 + d1).to(tl.bfloat16).to(tl.float32)
    v0 = (c0 * x0).to(tl.bfloat16).to(tl.float32)
    v1 = (c1 * x1).to(tl.bfloat16).to(tl.float32)
    conv = (v0 + v1).to(tl.bfloat16)

    residual = tl.load(Residual + row * R_ROW + channel, mask=active, other=0.0).to(
        tl.float32
    )
    # HIP's add_rmsnorm carries `epsilon` as a double and Triton receives a
    # runtime fp32 scalar here; cast explicitly, and note that `tl.rsqrt` and
    # the reduction tree are also small ULP-difference sources besides the
    # rounding points above.
    eps = eps.to(tl.float32)
    summed = conv.to(tl.float32) + residual
    tl.store(
        ResidualOut + row * CHANNELS + channel, summed.to(tl.bfloat16), mask=active
    )

    sum_sq = tl.sum(summed * summed, axis=0)
    rstd = tl.rsqrt(sum_sq / CHANNELS + eps)
    weight = tl.load(Weight + channel * W_ROW, mask=active, other=0.0).to(tl.float32)
    tl.store(
        Out + row * CHANNELS + channel,
        ((summed * rstd) * weight).to(tl.bfloat16),
        mask=active,
    )


def conv_finish_add_rmsnorm(
    hidden,
    delta,
    base,
    residual,
    weight,
    block_width,
    group_size,
    eps,
    num_warps=8,
):
    """Run ``conv.finish(hidden, delta, base)`` + residual add + RMSNorm.

    ``hidden`` is [B, T, H] contiguous BF16, ``delta`` the finish coefficients
    [B, T, kernel, H // group_size] (a strided view is fine), ``base`` the
    finish side of ``base_kernel`` [kernel, H], ``residual`` [B*T, H]
    contiguous BF16 and ``weight`` [H] BF16.  Returns ``(out, residual_out)``,
    both [B*T, H] BF16, matching the separate ``conv.finish`` followed by
    ``RMSNorm(out, residual)`` call's BF16 rounding points and FP32 variance.
    """
    assert hidden.ndim == 3 and hidden.is_contiguous()
    batch, length, channels = hidden.shape
    rows = batch * length
    assert hidden.dtype == torch.bfloat16
    assert delta.ndim == 4 and delta.dtype == torch.bfloat16
    assert base.ndim == 2 and base.shape[1] == channels
    assert base.dtype == torch.bfloat16
    assert residual.shape == (rows, channels) and residual.is_contiguous()
    assert residual.dtype == torch.bfloat16
    assert weight.shape == (channels,) and weight.is_contiguous()
    assert weight.dtype == torch.bfloat16
    out = torch.empty((rows, channels), dtype=hidden.dtype, device=hidden.device)
    residual_out = torch.empty_like(residual)
    if rows == 0:
        return out, residual_out
    _conv_finish_add_rmsnorm_kernel[(rows,)](
        hidden,
        delta,
        base,
        residual,
        weight,
        out,
        residual_out,
        length,
        block_width,
        channels,
        group_size,
        *hidden.stride(),
        *delta.stride(),
        *base.stride(),
        residual.stride(0),
        weight.stride(0),
        float(eps),
        BLOCK=triton.next_power_of_2(channels),
        num_warps=num_warps,
        enable_fp_fusion=False,
    )
    return out, residual_out


class GroupedCausalConv(nn.Module):
    """DFlash2's two-tap dynamic depthwise convolution around one sublayer.

    A port of SpecForge's ``GroupedCausalConv`` for inference. Each draft block
    (``block_width`` = ``num_speculative_tokens`` positions) is independent; the
    taps never cross its boundary (position 0 reads zero padding). The kernel is
    a learned ``base_kernel`` plus a per-position dynamic correction projected
    from the current hidden state, with ``group_size`` channels sharing one
    dynamic coefficient. ``base_kernel`` is identity-init (tap 0 = 1) and
    ``kernel_projection`` zero-init, so a fresh conv is a no-op.

    ``prepare`` returns the input-side convolution and the output-side
    coefficients; run the sublayer on the former and pass the latter to
    ``finish``. One projection serves both sides.
    """

    def __init__(
        self,
        hidden_size: int,
        kernel_size: int,
        group_size: int,
        block_width: int,
        device=None,
        dtype=None,
    ):
        super().__init__()
        if hidden_size % group_size:
            raise ValueError("group_size must divide hidden_size")
        self.hidden_size = hidden_size
        self.kernel_size = kernel_size
        self.group_size = group_size
        self.num_groups = hidden_size // group_size
        self.block_width = block_width
        self.base_kernel = nn.Parameter(
            torch.empty(2, kernel_size, hidden_size, device=device, dtype=dtype)
        )
        # Keep the plain nn.Linear module so the checkpoint key
        # `kernel_projection.weight` and the weight loader are unchanged;
        # `prepare` runs its BF16 GEMM through `tgemm.mm` (FlyDSL rows under
        # the strict model scope), the same public entry as the other draft
        # linears.
        self.kernel_projection = nn.Linear(
            hidden_size,
            2 * kernel_size * self.num_groups,
            bias=False,
            device=device,
            dtype=dtype,
        )

    def _convolve(self, hidden: torch.Tensor, delta: torch.Tensor, *, side: int):
        if (
            hidden.is_cuda
            and not torch.is_grad_enabled()
            and self.kernel_size == 2
            and hidden.numel() > 0
            and hidden.shape[1] % self.block_width == 0
            and hidden.dtype == delta.dtype == self.base_kernel.dtype == torch.bfloat16
        ):
            return two_tap_conv(
                hidden, delta, self.base_kernel[side], self.block_width, self.group_size
            )
        # hidden [B, T, H]; delta [B, T, kernel, groups]; T a multiple of block.
        b, length, _ = hidden.shape
        bw = self.block_width
        nb = length // bw
        blocks = hidden.reshape(b, nb, bw, self.num_groups, self.group_size)
        dyn = delta.reshape(b, nb, bw, self.kernel_size, self.num_groups)
        base = self.base_kernel[side].reshape(
            1, 1, 1, self.kernel_size, self.num_groups, self.group_size
        )
        coef = base + dyn.unsqueeze(-1)  # [b, nb, bw, kernel, groups, group_size]
        out = coef[:, :, :, 0] * blocks  # tap 0: self
        for tap in range(1, self.kernel_size):
            shifted = torch.zeros_like(blocks)
            shifted[:, :, tap:] = blocks[:, :, : bw - tap]  # x_{t-tap}, zero pad
            out = out + coef[:, :, :, tap] * shifted
        return out.reshape(b, length, self.hidden_size)

    def prepare(self, hidden: torch.Tensor):
        weight = self.kernel_projection.weight
        if (
            hidden.is_cuda
            and not torch.is_grad_enabled()
            and hidden.dtype == torch.bfloat16
            and hidden.is_contiguous()
            and weight.dtype == torch.bfloat16
            and weight.is_contiguous()
        ):
            # Public tuned BF16 GEMM entry.  Under an active strict FlyDSL
            # model scope a lookup miss selects the scope's FlyDSL default
            # config for this (N, K) or raises ScopeCoverageError (never
            # hipBLASLt); outside a strict scope the legacy tuned table applies
            # and may fall back to torch.  No host synchronization, so it
            # captures in the draft CUDA graph.  Do not catch
            # ScopeCoverageError here: strict coverage must fail loud.
            projected = tgemm.mm(hidden, weight, None, otype=hidden.dtype)
        else:
            projected = self.kernel_projection(hidden)
        coef = projected.reshape(
            *hidden.shape[:-1], 2, self.kernel_size, self.num_groups
        )
        return (
            self._convolve(hidden, coef[..., 0, :, :], side=0),
            coef[..., 1, :, :],
        )

    def finish(self, hidden: torch.Tensor, coefficients: torch.Tensor):
        return self._convolve(hidden, coefficients, side=1)


class CandidateSelector(nn.Module):
    """DFlash2's low-rank candidate-path selector (SpecForge port).

    Scores a transition into each candidate ``b`` from predecessor ``a`` as
    ``S(a, b) = U(b) + <A(a) * H(h), B(b)>`` with ``A`` = ``predecessor_codebook``,
    ``B`` = ``successor_codebook`` ([vocab, rank] parameters) and ``H`` =
    ``hidden_projection``. ``greedy_path`` walks one coherent path through the
    per-position top-k candidate lists, which is the block the draft proposes.
    """

    def __init__(
        self,
        hidden_size: int,
        vocab_size: int,
        state_rank: int,
        top_k: int,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.top_k = int(top_k)
        self.predecessor_codebook = nn.Parameter(
            torch.empty(int(vocab_size), int(state_rank), device=device, dtype=dtype)
        )
        self.successor_codebook = nn.Parameter(
            torch.empty(int(vocab_size), int(state_rank), device=device, dtype=dtype)
        )
        self.hidden_projection = nn.Linear(
            int(hidden_size), int(state_rank), bias=False, device=device, dtype=dtype
        )
        self._use_tgemm = get_gfx_runtime() == "gfx1250"

    def score_candidates(
        self, candidate_ids, unary_logits, hidden_states, predecessor_ids
    ):
        predecessor = self.predecessor_codebook[predecessor_ids]  # [B, r]
        successor = self.successor_codebook[candidate_ids]  # [B, k, r]
        context = predecessor * self.hidden_projection(hidden_states)  # [B, r]
        transition = torch.einsum("br,bkr->bk", context.float(), successor.float())
        return unary_logits + transition

    def greedy_path(self, candidate_ids, unary_logits, hidden_states, anchor_token_ids):
        # candidate_ids [B, T, k]; unary_logits [B, T, k]; hidden [B, T, H]; anchor [B].
        predecessor_ids = anchor_token_ids
        path = []
        for position in range(candidate_ids.shape[1]):
            scores = self.score_candidates(
                candidate_ids[:, position],
                unary_logits[:, position],
                hidden_states[:, position],
                predecessor_ids,
            )
            selected = scores.argmax(dim=-1, keepdim=True)
            predecessor_ids = candidate_ids[:, position].gather(1, selected)[:, 0]
            path.append(predecessor_ids)
        return torch.stack(path, dim=1)  # [B, T]

    def fused_walk_unsupported(self) -> str | None:
        """Why the fused Triton walk cannot score this selector's codebooks, or
        None: bf16 and contiguous, with a power-of-two ``top_k`` and rank."""
        pc, sc = self.predecessor_codebook, self.successor_codebook
        r = pc.shape[1]
        k = self.top_k
        if pc.dtype != torch.bfloat16 or sc.dtype != torch.bfloat16:
            return f"codebooks are {pc.dtype} / {sc.dtype}, not bfloat16"
        if not (pc.is_contiguous() and sc.is_contiguous()):
            return "codebooks are not contiguous"
        if (k & (k - 1)) != 0 or (r & (r - 1)) != 0:
            return f"top_k={k} and state_rank={r} must be powers of two"
        return None

    def fused_walk_supported(self, hidden_states) -> bool:
        return (
            self.fused_walk_unsupported() is None
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.is_cuda
        )

    def _project_for_walk(self, hidden_states):
        """One BF16 GEMM over all positions for both fused candidate walks."""
        b, t, h = hidden_states.shape
        flat = hidden_states.reshape(b * t, h)
        # Tune the narrow selector on gfx1250 only. A different reduction
        # order on other GPUs can change which candidate wins.
        if self._use_tgemm:
            proj = tgemm.mm(flat, self.hidden_projection.weight, None)
        else:
            proj = self.hidden_projection(flat)
        return proj.view(b, t, -1)

    def greedy_path_fused(
        self, candidate_ids, unary_logits, hidden_states, anchor_token_ids
    ):
        return candidate_walk(
            candidate_ids,
            unary_logits,
            self._project_for_walk(hidden_states),
            self.predecessor_codebook.data,
            self.successor_codebook.data,
            anchor_token_ids,
        )

    def sample_path(
        self,
        candidate_ids,
        unary_logits,
        hidden_states,
        anchor_token_ids,
        sampling,
    ):
        """The probabilistic block walk, pure torch (`sample_path_fused`'s
        CPU / eager reference).

        Per request, left to right: a row with ``temperature > SAMPLER_EPS``
        and a staged q row draws its token from ``softmax(score / T)`` over
        the k candidates sorted ascending by id (SGLang's DFlash2
        `sample_path`), and writes the stored q -- ids, probs, ``(K, xslot)``
        -- into its `SparseQStore` row. A greedy or un-staged row takes the
        exact argmax (`greedy_path`'s tie rule) and writes no q. Returns the
        drafted ids [B, T] int64."""
        bsz, steps, k = candidate_ids.shape
        r = self.predecessor_codebook.shape[1]
        store = sampling.q_store
        store_ids, store_probs, store_meta = store.ids, store.probs, store.meta
        if store_ids.shape[1] < k:
            raise ValueError(f"q store width {store_ids.shape[1]} cannot hold {k}")
        if store_probs.shape != store_ids.shape:
            raise ValueError("q store probs and ids shapes differ")
        if store_meta.shape != (store_ids.shape[0], 2):
            raise ValueError(f"q store meta shape {tuple(store_meta.shape)}")
        h = hidden_states.reshape(bsz * steps, hidden_states.shape[-1])
        proj = self.hidden_projection(h).view(bsz, steps, r)
        anchor = anchor_token_ids.to(torch.int64)
        seed = int(sampling.seed.reshape(-1)[0].item())
        slots = torch.arange(k, device=candidate_ids.device)
        path = []
        for bi in range(bsz):
            pred = int(anchor[bi].item())
            q_base = int(sampling.q_row_base[bi].item())
            temp = float(sampling.temperatures[bi].item())
            sampled_row = temp > SAMPLER_EPS and q_base >= 0
            for t in range(steps):
                cid = candidate_ids[bi, t].to(torch.int64)
                unary = unary_logits[bi, t].to(torch.float32)
                prow = self.predecessor_codebook[pred]
                succ = self.successor_codebook[cid]
                ctx = (prow.float() * proj[bi, t].float()).to(torch.bfloat16).float()
                score = unary + torch.einsum("r,kr->k", ctx, succ.float())
                if not sampled_row:
                    best = score.max()
                    tied = score == best
                    top_u = unary.masked_fill(~tied, float("-inf")).max()
                    tied = tied & (unary == top_u)
                    pred = int(cid.masked_fill(~tied, (1 << 63) - 1).min().item())
                    path.append(pred)
                    continue
                order = torch.argsort(cid, stable=True)
                s_cid = cid[order]
                s_score = score[order]
                scaled = s_score / temp
                w = torch.exp(scaled - scaled.max())
                z = w.sum()
                sound = bool(torch.isfinite(z).item() and float(z.item()) > 0.0)
                if sound:
                    q = w / z
                else:
                    best_s = s_score.max()
                    top_slot = int(slots.masked_fill(s_score != best_s, k).min().item())
                    if top_slot >= k:
                        top_slot = 0
                    q = (slots == top_slot).to(torch.float32)
                cdf = torch.cumsum(q, dim=0)
                u = philox_uniform(seed, bi * steps + t, device=s_score.device)
                has_mass = q > 0.0
                first_pass = int(
                    slots.masked_fill(~((cdf > u) & has_mass), k).min().item()
                )
                last_mass = int(slots.masked_fill(~has_mass, 0).max().item())
                chosen = first_pass if first_pass < k else last_mass
                pred = int(s_cid[chosen].item())
                q_row = q_base + t
                store_ids[q_row, :k] = s_cid.to(torch.int32)
                store_probs[q_row, :k] = q
                store_meta[q_row, 0] = k
                store_meta[q_row, 1] = chosen
                path.append(pred)
        return torch.tensor(path, dtype=torch.int64, device=candidate_ids.device).view(
            bsz, steps
        )

    def sample_path_fused(
        self,
        candidate_ids,
        unary_logits,
        hidden_states,
        anchor_token_ids,
        sampling,
    ):
        """`sample_path` as one Triton kernel (`candidate_walk_sampled`):
        the per-position hidden projections are one GEMM first."""
        return candidate_walk_sampled(
            candidate_ids,
            unary_logits,
            self._project_for_walk(hidden_states),
            self.predecessor_codebook.data,
            self.successor_codebook.data,
            anchor_token_ids,
            sampling.q_store,
            sampling.q_row_base,
            sampling.temperatures,
            sampling.seed,
        )


class MuseSparkDFlash2Attention(nn.Module):
    """One DSpark GQA draft layer's attention, with a second entry for context rows.

    `forward` is the block pass over the noise stream. `write_context_kv` is the
    target-derived half: it runs the same k/v projections over the projected aux
    context and scatters the result into this layer's rows of the draft's own KV
    pool, so the block pass then attends context and noise in one call.
    """

    def __init__(
        self,
        config,
        layer_num: int,
        quant_config=None,
        prefix: str = "",
    ):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.total_num_heads = config.num_attention_heads
        self.total_num_kv_heads = config.num_key_value_heads
        self.head_dim = _head_dim(config)

        # Plain TP: the draft is outside the target's DCP group, so `o_proj`'s
        # input shard is exactly the head slice the read produces.
        self.qkv_proj = QKVParallelLinear(
            self.hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.num_heads = self.qkv_proj.num_heads
        self.num_kv_heads = self.qkv_proj.num_kv_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )

        # Per-head QK-norm; the context write norms k alone.
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.qk_norm = DualRMSNorm(
            self.q_norm,
            self.k_norm,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            prefix=f"{prefix}.qk_norm",
        )

        self.rotary_emb = get_rope(
            self.head_dim,
            rotary_dim=self.head_dim,
            **draft_rope_kwargs(config, is_neox_style=True),
        )

        self.kv = KVCacheBinding(layer_num)
        self.block_attn = None

    def use_block_read(self, block_attn) -> None:
        """Read the block through `block_attn`, and bind only a pool it was
        built for."""
        self.block_attn = block_attn
        self.kv.check_cache = block_attn.check_cache

    def _qkv(self, hidden_states: torch.Tensor):
        qkv = linear_out(self.qkv_proj(hidden_states))
        return qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor):
        """One block pass: write this block's own K/V, then attend non-causally.

        Not the paged `Attention` op, which is causal on every arm and would
        mask silently.
        """
        fwd_ctx = get_forward_context()
        attn_metadata = fwd_ctx.attn_metadata

        q, k, v = self._qkv(hidden_states)
        q, k = self.qk_norm(q, k)
        # Norm, then rope: the reference's order.
        q, k = self.rotary_emb(positions, q, k)

        n = q.shape[0]
        if not self.kv.bound:
            # Warmup runs before the pool is allocated, and still has to run
            # the rest of the block so profiling counts its activations.
            o = q.new_zeros((n, self.num_heads * self.head_dim))
            return linear_out(self.o_proj(o))
        k_cache, v_cache = self.kv.k_cache, self.kv.v_cache

        # The write goes FIRST: the read takes the block's own T rows out of
        # the pool with the prefix, and the next block's prefix is these rows.
        self._write_kv(k, v, attn_metadata.slot_mapping[:n], k_cache, v_cache)
        o = self._attend_non_causal(q, attn_metadata, k_cache, v_cache)
        return linear_out(self.o_proj(o))

    def _write_kv(self, k, v, slot_mapping, k_cache, v_cache) -> None:
        """Scatter K/V into this layer's rows of the pool: the block's own rows
        on the block pass, the context rows on `write_context_kv`.
        """
        if k_cache.dtype.itemsize == 1:
            # The pool's scale is 1.0 (`kv_pool_spec`), and a plain cast turns
            # an out-of-range value into NaN, which a context row -- written
            # once -- would carry for the request's life. Saturate, as the read
            # does for q.
            fmax = torch.finfo(k_cache.dtype).max
            k = k.clamp(-fmax, fmax)
            v = v.clamp(-fmax, fmax)
        aiter.reshape_and_cache_flash(
            k.view(-1, self.num_kv_heads, self.head_dim),
            v.view(-1, self.num_kv_heads, self.head_dim),
            k_cache,
            v_cache,
            slot_mapping,
            "fp8" if k_cache.dtype.itemsize == 1 else "auto",
            self.kv.k_scale,
            self.kv.v_scale,
        )

    def _attend_non_causal(self, q, attn_metadata, k_cache, v_cache):
        """Read the context and the whole block with the selected backend.

        Keys are `[0, context_lens[b])` of the pool, the T block rows included;
        `block_tables` is entry-granular, as the `fa_views` page is. No LSE
        merge: outside the DCP group the local read is the whole softmax.
        """
        bs = attn_metadata.block_tables.shape[0]
        o = self.block_attn(
            q.view(-1, self.num_heads, self.head_dim),
            k_cache,
            v_cache,
            attn_metadata.block_tables,
            attn_metadata.context_lens[:bs],
            self.kv.k_scale,
            self.kv.v_scale,
        )
        return o.reshape(-1, self.num_heads * self.head_dim)

    def write_context_kv(
        self,
        ctx_hidden: torch.Tensor,  # [N, hidden] projected aux context
        positions: torch.Tensor,  # [N] absolute positions
        slot_mapping: torch.Tensor,  # [N] destination slots in the draft pool
    ) -> None:
        """Project the target-derived context and cache it as this layer's K/V.

        Only the k and v rows of the fused QKV weight run: the context rows
        never need a query. The draft is BF16 (`draft_quant_config`), whose
        merged weight is the shards' rows laid end to end, so the row slice is a
        contiguous view of exactly the k and v shards.
        """
        kv = tgemm.mm(ctx_hidden, self.qkv_proj.weight[self.q_size :], None)
        k, v = kv.split([self.kv_size, self.kv_size], dim=-1)
        # v is not normed, matching the reference.
        k = self.k_norm(k)
        # Absolute positions, so a cached row stays valid on every later step.
        k = self.rotary_emb(positions, k)
        self._write_kv(k, v, slot_mapping, self.kv.k_cache, self.kv.v_cache)


def _dflash_cfg(config, key, default=None):
    df = getattr(config, "dflash_config", None) or {}
    if isinstance(df, dict):
        return df.get(key, default)
    return getattr(df, key, default)


class MuseSparkDFlash2DecoderLayer(DSparkGQADecoderLayer):
    def __init__(
        self,
        config,
        layer_num: int,
        quant_config=None,
        prefix: str = "",
        block_width: int = 1,
    ):
        super().__init__()
        self.self_attn = MuseSparkDFlash2Attention(
            config,
            layer_num,
            quant_config,
            prefix=f"{prefix}.self_attn",
        )
        # SpecForge builds this draft on a plain Qwen3 config; its MLP is Qwen3's.
        self.mlp = Qwen3MLP(
            config.hidden_size,
            config.intermediate_size,
            config.hidden_act,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        # DFlash2's grouped dynamic conv wraps each sublayer over the draft block.
        kernel_size = int(_dflash_cfg(config, "conv_kernel_size", 2))
        group_size = int(_dflash_cfg(config, "conv_group_size", 16))
        self.attention_conv = GroupedCausalConv(
            config.hidden_size, kernel_size, group_size, block_width
        )
        self.mlp_conv = GroupedCausalConv(
            config.hidden_size, kernel_size, group_size, block_width
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Same pre-norm flow as the base, with the two-tap conv wrapping each
        # sublayer. The block stream is [B*T, H]; the conv is block-local, so it
        # reshapes to [B, T, H] around the flat sublayer call and back.
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self._conv_sublayer(
            self.attention_conv,
            hidden_states,
            lambda h: self.self_attn(positions, h),
        )
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self._conv_sublayer(self.mlp_conv, hidden_states, self.mlp)
        return hidden_states, residual

    def _conv_sublayer(self, conv, hidden_flat, sublayer):
        bw = conv.block_width
        h = hidden_flat.view(-1, bw, conv.hidden_size)  # [B, T, H]
        conv_in, out_coef = conv.prepare(h)
        out = sublayer(conv_in.reshape(-1, conv.hidden_size))
        out = out.view(-1, bw, conv.hidden_size)
        return conv.finish(out, out_coef).reshape(-1, conv.hidden_size)

    def _conv_sublayer_prepare(self, conv, hidden_flat, sublayer):
        bw = conv.block_width
        h = hidden_flat.view(-1, bw, conv.hidden_size)  # [B, T, H]
        conv_in, out_coef = conv.prepare(h)
        out = sublayer(conv_in.reshape(-1, conv.hidden_size))
        return out.view(-1, bw, conv.hidden_size), out_coef

    @staticmethod
    def _fuse_conv_finish_norm_eligible(conv, out, out_coef, residual, norm) -> bool:
        weight = getattr(norm, "weight", None)
        return (
            residual is not None
            and out.is_cuda
            and not torch.is_grad_enabled()
            and conv.kernel_size == 2
            and out.numel() > 0
            and out.shape[1] % conv.block_width == 0
            and out.dtype
            == out_coef.dtype
            == conv.base_kernel.dtype
            == residual.dtype
            == torch.bfloat16
            and weight is not None
            and weight.dtype == torch.bfloat16
            and weight.numel() == conv.hidden_size
            and weight.shape == (conv.hidden_size,)
            and residual.shape == (out.shape[0] * out.shape[1], conv.hidden_size)
            and out.is_contiguous()
            and residual.is_contiguous()
            and weight.is_contiguous()
            and getattr(norm, "x_pad_to_multiple", 0) == 0
            and not getattr(norm, "fused_allreduce", False)
            and not getattr(norm, "use_fused_quant", False)
            # Existing ATOM switch: model-sensitive RMSNorm rounds the
            # normalised activation to BF16 before multiplying by the weight,
            # so the fused default-rounding kernel must not run under it.
            and not envs.ATOM_USE_MODEL_SENSITIVE_RMSNORM
        )

    def _conv_finish_norm(self, conv, out, out_coef, residual, norm):
        if self._fuse_conv_finish_norm_eligible(conv, out, out_coef, residual, norm):
            return conv_finish_add_rmsnorm(
                out,
                out_coef,
                conv.base_kernel[1],
                residual,
                norm.weight,
                conv.block_width,
                conv.group_size,
                norm.eps,
            )
        out = conv.finish(out, out_coef).reshape(-1, conv.hidden_size)
        return norm(out, residual)

    def forward_with_norm(self, positions, hidden_states, residual, next_norm):
        """One layer whose input is already normed, with each sublayer's
        conv.finish fused into its following residual add + RMSNorm."""
        out, out_coef = self._conv_sublayer_prepare(
            self.attention_conv,
            hidden_states,
            lambda h: self.self_attn(positions, h),
        )
        hidden_states, residual = self._conv_finish_norm(
            self.attention_conv,
            out,
            out_coef,
            residual,
            self.post_attention_layernorm,
        )
        out, out_coef = self._conv_sublayer_prepare(
            self.mlp_conv, hidden_states, self.mlp
        )
        hidden_states, residual = self._conv_finish_norm(
            self.mlp_conv, out, out_coef, residual, next_norm
        )
        return hidden_states, residual


def _check_rope_covers(max_model_len: int, rope_rows: int) -> None:
    """Refuse a `max_model_len` past the draft's rope cache.

    Both passes clamp their positions to the cache's last row. Only rows past
    `max_model_len` reach the clamp: verify rows up to `mtp_k` past the
    request's last token, and block rows up to T past its anchor. The block
    rewrites those rows before it reads them, or the request has finished.
    """
    if max_model_len > rope_rows:
        raise ValueError(
            f"max_model_len {max_model_len} exceeds the DSpark GQA draft's rope "
            f"cache of {rope_rows} positions; lower --max-model-len to at "
            f"most {rope_rows}"
        )


class MuseSparkDFlash2(DSparkDraftModel):
    """The Muse-Spark-Open DFlash2 draft (``RadixArk/Muse-Spark-Open-DFlash2``).

    A SpecForge DFlash2 checkpoint: 5 Qwen3-style GQA layers tapping the target's
    hidden states at ``target_layer_ids``, each sublayer wrapped by a two-tap
    grouped dynamic convolution (``attention_conv`` / ``mlp_conv``), and a block
    sampled by a low-rank ``candidate_selector`` walk over the target LM head's
    top-k rather than a Markov head. Registered as ``DFlash2DraftModel``.
    ``embed_tokens`` and ``lm_head`` are the target's (``share_with_target``).
    """

    block_attention_is_mla = False
    supports_context_kv_graph = True
    kv_pool_spec = DraftKvPoolSpec()
    # DFlash2 samples probabilistically through its candidate-selector walk
    # when `draft_sampling` is bound (`ATOM_SPEC_LOSSLESS_SAMPLING`), verified
    # token by token (standard ratio verify).
    supports_lossless_draft = True
    lossless_block_verify = False
    lossless_unpins_greedy_admission = True

    packed_modules_mapping: ClassVar[dict[str, tuple]] = {
        "q_proj": ("qkv_proj", "q"),
        "k_proj": ("qkv_proj", "k"),
        "v_proj": ("qkv_proj", "v"),
        "gate_proj": ("gate_up_proj", 0),
        "up_proj": ("gate_up_proj", 1),
    }

    # The checkpoint's final norm is `norm`; the base `block_backbone` reads
    # `final_norm`. Prefix-anchored: `hidden_norm` and the layers' norms keep
    # their names.
    weights_mapper = WeightsMapper(orig_to_new_prefix={"norm.": "final_norm."})

    # confidence_head predicts a per-position accept probability and is used at
    # training time (and by SGLang for adaptive block length); ATOM runs a fixed
    # block, so it is never read. embed_tokens / lm_head are the target's.
    skip_weight_prefixes: ClassVar[list[str]] = [
        "confidence_head.",
        "embed_tokens.",
        "lm_head.",
    ]

    def __init__(self, atom_config, layer_offset: int = 0):
        super().__init__()
        config = atom_config.hf_config
        # BF16 only: `--online_quant_config` would otherwise re-quantize every
        # draft linear its exclude list misses.
        quant_config = draft_quant_config(config, draft="Muse-Spark-Open DFlash2")

        self.draft_block_has_anchor = True
        self.config = config
        self.vocab_size = int(config.vocab_size)
        self.hidden_size = config.hidden_size

        # Aux fusion: [N, hidden * len(target_layer_ids)] -> [N, hidden].
        # Under TP4 the K dimension is split across ranks (RowParallelLinear):
        # each rank loads a contiguous 1/tp slice of the concatenated
        # [tap0, ..., tap(last)] columns, which may span tap boundaries, and
        # the TP all-reduce sums the partial rows. The checkpoint matrix
        # [hidden, hidden * num_taps] is divided by RowParallelLinear.weight_loader
        # on dim 1, so no loader or checkpoint key changes; the replicated
        # layout read the full weight on every rank. Only TP4 has the strict
        # FlyDSL tuned rows for the resulting K = 40960 / 4 = 10240, so other
        # TP configurations keep the replicated layout and its table coverage.
        in_features = self.hidden_size * len(config.dspark_target_layer_ids)
        tp_size = get_tp_group().world_size
        # 5 taps * 8192 = 40960: the only shape the tuned K=10240 rows cover.
        self._fc_row_sharded = tp_size == 4 and in_features == 40960
        if self._fc_row_sharded:
            self.fc = RowParallelLinear(
                in_features,
                self.hidden_size,
                bias=False,
                reduce_results=True,
                prefix="fc",
            )
        else:
            self.fc = ReplicatedLinear(
                in_features,
                self.hidden_size,
                bias=False,
                prefix="fc",
            )
        self.hidden_norm = RMSNorm(self.hidden_size, eps=config.rms_norm_eps)

        # Muse trains on one anchor and seven prediction positions.
        self._block_width = (
            int(atom_config.speculative_config.num_speculative_tokens) + 1
        )
        if self._block_width != int(_dflash_cfg(config, "block_size", 8)):
            raise ValueError("Muse DFlash2 requires the checkpoint block width")
        self.layers = nn.ModuleList(
            [
                MuseSparkDFlash2DecoderLayer(
                    config,
                    layer_offset + i,
                    quant_config,
                    prefix=f"layers.{i}",
                    block_width=self._block_width,
                )
                for i in range(config.num_hidden_layers)
            ]
        )
        self.final_norm = RMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        # The last row of the rope cache. YaRN sizes it from
        # `original_max_position_embeddings * factor`, which equals the target's
        # default `max_model_len`, while block positions reach T past it.
        self._rope_max_row = (
            int(self.layers[0].self_attn.rotary_emb.cos_cache.shape[0]) - 1
        )
        _check_rope_covers(int(atom_config.max_model_len), self._rope_max_row + 1)
        self.init_block_fields(config)

        # Bound by `share_with_target`.
        self.embed_tokens = None
        self.lm_head = None

        # `prepare_paged_block`'s per-request allocation.
        self._alloc_cap = AllocationCap(
            int(atom_config.max_num_seqs), torch.get_default_device()
        )

        # One block read for every layer, built before any capture, for the
        # pool `draft_kv_builder` builds from the same two calls, and the
        # per-rank heads the layers project. The block is `mtp_k + 1` rows
        # wide: the anchor plus `num_speculative_tokens` proposal rows.
        attn = self.layers[0].self_attn
        if set(config.layer_types) != {"sliding_attention"} or getattr(
            config, "sliding_window_sink", 0
        ):
            raise ValueError(
                "This Muse draft requires a homogeneous sliding window without sinks"
            )
        if get_gfx_runtime() == "gfx1250":
            # aiter's sliding-window route there walks the whole context.
            block_attn = DSparkGQAWindowWalkAttention(
                num_query_heads=attn.num_heads,
                num_kv_heads=attn.num_kv_heads,
                head_size=attn.head_dim,
                block_size=int(self.kv_pool_spec.entry_tokens(atom_config)),
                kv_dtype=draft_kv_dtype(atom_config),
                softmax_scale=attn.head_dim**-0.5,
                window=int(config.sliding_window),
            )
        else:
            block_attn = DSparkGQABlockAttention(
                torch.get_default_device(),
                max_bs=int(atom_config.max_num_seqs),
                max_model_len=int(atom_config.max_model_len),
                num_kv_heads=attn.num_kv_heads,
                window_left=int(config.sliding_window) - 1,
                head_size=attn.head_dim,
                block_size=int(self.kv_pool_spec.entry_tokens(atom_config)),
                kv_dtype=draft_kv_dtype(atom_config),
                softmax_scale=attn.head_dim**-0.5,
            )
        for layer in self.layers:
            layer.self_attn.use_block_read(block_attn)

    def block_backbone(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        num_draft: int,
    ):
        """The parallel block pass, fusing each sublayer's conv finish with
        the residual add + RMSNorm that follows it.  The first layer's input
        norm has no residual yet, so it stays a standalone RMSNorm; every
        later layer's input norm is the previous layer's MLP tail norm and the
        final norm is the last layer's MLP tail norm."""
        hidden = self.embed_block(input_ids, num_draft)
        positions = self.rope_positions(positions)
        layers = self.layers
        residual = hidden
        hidden = layers[0].input_layernorm(hidden)
        for index, layer in enumerate(layers):
            next_norm = (
                layers[index + 1].input_layernorm
                if index + 1 < len(layers)
                else self.final_norm
            )
            hidden, residual = layer.forward_with_norm(
                positions, hidden, residual, next_norm
            )
        return hidden

    def prepare_paged_block(
        self,
        attn_metadata,
        block_tables,
        block_positions,  # [running_bs, T]
        slots,  # [running_bs, T] the block's KV write slots
        ctx_lens,  # [running_bs] anchor + 1 + T, read as `context_lens`
        allocated_pages,  # [>= scheduled_bs] host, blocks each request holds
        scheduled_bs: int,
        entry_tokens: int,  # tokens one block id spans, the slots' unit
    ) -> None:
        """Keep the block inside the blocks each request was allocated.

        The block writes up to T positions past the anchor, which can run past
        the scheduler's allocation; that table column reads as block 0, another
        request's entry. Such positions are neither written (slot -1) nor read
        (the context is capped at the allocation), as MiniMax-M3.1's draft does.
        """
        alloc = self._alloc_cap.apply(
            allocated_pages, scheduled_bs, block_positions, slots, entry_tokens
        )
        torch.minimum(ctx_lens, alloc, out=ctx_lens)

    def fused_block_metadata_ok(self) -> bool:
        """Whether ``build_block_metadata`` serves this draft's block: one
        launch stages the anchors, the block's positions and slots and each
        request's context length."""
        return True

    def build_block_metadata(
        self,
        attn_metadata,
        block_tables: torch.Tensor,  # [running_bs, W] page ids
        anchor_positions: torch.Tensor,  # [running_bs] int64 out
        block_positions: torch.Tensor,  # [running_bs, T] int64 out
        slots: torch.Tensor,  # [running_bs, T] int64 out
        ctx_lens: torch.Tensor,  # [running_bs] int32 out
        allocated_pages,  # [>= scheduled_bs] host, or a device int32 tensor
        scheduled_bs: int,
        entry_tokens: int,  # tokens one block id spans, the slots' unit
        pad_ctx_len: int,
        stage,  # (next_token_ids, positions, rows, ids_out): the anchors to stage
        *,
        ctx_n_tensor=None,
    ) -> None:
        """The block's whole paged metadata, anchors staged, in one launch
        (``stage_block_fused_kernel``): what the proposer's generic build
        (``_stage_anchors_kernel`` + the position ramp + ``_stage_block_kernel``)
        and ``prepare_paged_block`` build, bit-identical. ``allocated_pages`` as
        a device tensor (published with the step's inputs) skips the
        host-to-device copy; ``ctx_n_tensor``, when given, receives ``T`` in
        the same launch so the kernel reading the staged context rows folds
        them in."""
        running_bs, T = block_positions.shape
        alloc = (
            allocated_pages
            if isinstance(allocated_pages, torch.Tensor)
            else self._alloc_cap.upload(allocated_pages, scheduled_bs, running_bs)
        )
        next_ids, positions, anchor_rows, ids_out = stage
        write_ctx_n = 1 if ctx_n_tensor is not None else 0
        ctx_n = ctx_n_tensor if ctx_n_tensor is not None else alloc
        stage_block_fused_kernel[(running_bs,)](
            anchor_positions,
            block_tables,
            block_tables.stride(0),
            block_tables.shape[1],
            alloc,
            next_ids,
            positions,
            anchor_rows,
            ids_out,
            block_positions,
            slots,
            ctx_lens,
            ctx_n,
            write_ctx_n,
            scheduled_bs,
            entry_tokens,
            pad_ctx_len,
            int(self.vocab_size) - 1,
            T=T,
            TP=next_pow2(T),
            num_warps=1,
        )

    # -- DFlash2 block fields + candidate-selector sampling ----------------

    def init_block_fields(self, config) -> None:
        """DFlash2 taps the target's plain residual stream (no aggregate),
        and samples the block with a low-rank candidate selector instead of a
        Markov head. ``target_aux_capture_spec`` is left to the base generic
        tap, so the draft reads the raw hidden states at ``target_layer_ids``.
        """
        self.noise_token_id = int(config.dspark_noise_token_id)
        self.target_layer_ids = tuple(config.dspark_target_layer_ids)
        self.candidate_selector = CandidateSelector(
            hidden_size=int(config.hidden_size),
            vocab_size=int(config.vocab_size),
            state_rank=int(_dflash_cfg(config, "selector_rank", 256)),
            top_k=int(_dflash_cfg(config, "selector_top_k", 16)),
        )
        self._output_multiplier = float(_dflash_cfg(config, "output_multiplier", 1.0))
        self._logit_softcap = _dflash_cfg(config, "final_logit_softcapping", None)

    def _transform_logits(self, logits: torch.Tensor) -> torch.Tensor:
        out = logits.float() * self._output_multiplier
        if self._logit_softcap is not None:
            cap = float(self._logit_softcap)
            out = torch.tanh(out / cap) * cap
        return out

    def head_and_sample(
        self, out, anchor_ids: torch.Tensor, num_draft: int, *, greedy: bool = False
    ):
        """DFlash2 block sampling: transform the unary logits, take the target
        LM head's top-k at each position, then walk the candidate lattice with
        the low-rank selector. Armed with lossless sampling (`draft_sampling`)
        and not ``greedy``, the walk samples from the candidates' softmax and
        publishes its q rows. Returns ``(draft_token_ids [B, T], None)``.
        """
        b = anchor_ids.shape[0]
        # The first hidden state belongs to the supplied anchor. Each remaining
        # state proposes exactly one token; the verifier sees anchor + 7.
        # One contiguous copy of the prediction rows replaces the two reshape
        # copies (the LM-head input and the walk's hidden-projection input).
        hidden = out.view(b, num_draft, -1)[:, 1:].contiguous()
        n_pred = num_draft - 1
        top_k = self.candidate_selector.top_k
        sampling = None if greedy else self.draft_sampling
        if self.candidate_selector.fused_walk_supported(hidden):
            # The transform (float, multiplier, softcap) is strictly monotone on the finite logits, so the top-k
            # of the raw logits are the same candidates; apply it to the k winners only instead of five passes over
            # [B*T, vocab].  The walk is one kernel (draft_walk) instead of ~85 graph nodes.
            flat = hidden.view(-1, hidden.shape[-1])
            if (
                top_k == draft_topk.TOP_K
                and flat.is_cuda
                and draft_topk.plain_tp_head(self.lm_head)
            ):
                # per-shard top-k + a [N, 2k] all-gather instead of the full-logits all-gather and a global torch.topk
                raw_vals, cand_ids = draft_topk.sharded_topk(self.lm_head, flat, top_k)
                raw_vals, cand_ids = raw_vals.view(b, n_pred, top_k), cand_ids.view(
                    b, n_pred, top_k
                )
            else:
                raw = self.lm_head(flat).view(b, n_pred, -1)
                raw_vals, cand_ids = raw.topk(top_k, dim=-1)  # [B, T, k]
            unary_vals = self._transform_logits(raw_vals)
            if sampling is None:
                drafts = self.candidate_selector.greedy_path_fused(
                    cand_ids, unary_vals, hidden, anchor_ids
                )
            else:
                drafts = self.candidate_selector.sample_path_fused(
                    cand_ids, unary_vals, hidden, anchor_ids, sampling
                )
            return drafts, None
        logits = self._transform_logits(
            self.lm_head(hidden.view(-1, hidden.shape[-1]))
        ).view(b, n_pred, -1)
        unary_vals, cand_ids = logits.topk(top_k, dim=-1)  # [B, T, k]
        if sampling is None:
            drafts = self.candidate_selector.greedy_path(
                candidate_ids=cand_ids,
                unary_logits=unary_vals,
                hidden_states=hidden,
                anchor_token_ids=anchor_ids,
            )
        else:
            drafts = self.candidate_selector.sample_path(
                cand_ids, unary_vals, hidden, anchor_ids, sampling
            )
        return drafts, None

    def share_with_target(self, target_base: nn.Module, loaded: set) -> None:
        """Bind embed/LM head from the Muse target. The drafter unwraps the
        multimodal wrapper to ``MuseSparkTextModel``, which carries
        ``embed_tokens`` directly; the untied ``lm_head`` is bound onto it by
        ``MuseSparkForConditionalGeneration.__init__`` so the draft can share it.
        """
        lm_head = target_base.lm_head
        target_vocab = int(
            getattr(lm_head, "num_embeddings", None) or lm_head.weight.shape[0]
        )
        if target_vocab != self.vocab_size:
            raise ValueError(
                f"{type(self).__name__} draft vocab {self.vocab_size} != target "
                f"vocab {target_vocab}; the draft shares the target's lm_head."
            )
        self.embed_tokens = target_base.embed_tokens
        self.lm_head = lm_head

    def _fc_input(self, taps):
        """This rank's K slice of the concatenated aux taps.

        Under TP4, ``RowParallelLinear`` owns columns
        ``[tp_rank * K/tp, (tp_rank + 1) * K/tp)`` of the joined
        ``[tap0, ..., tap(last)]`` tensor. Build only that slice from the
        per-tap views instead of materialising the full five-tap concat per
        rank; a tap may already be several taps joined under PP, in which case
        the generic concat + narrow path keeps the addressing correct. Other TP
        sizes keep the replicated ``fc`` and concatenate every tap.
        """
        if not self._fc_row_sharded:
            return self.concat_taps(taps)
        tp = self.fc.tp_size
        if tp == 1:
            return self.concat_taps(taps)
        width = self.fc.input_size  # K / tp
        start = self.fc.tp_rank * width
        end = start + width
        if len(taps) == 1:
            x = taps[0][:, start:end]
            return x if x.is_contiguous() else x.contiguous()
        if all(t.shape[-1] == self.hidden_size for t in taps):
            parts = []
            off = 0
            for t in taps:
                lo = max(start, off)
                hi = min(end, off + self.hidden_size)
                if lo < hi:
                    parts.append(t[:, lo - off : hi - off])
                off += self.hidden_size
                if off >= end:
                    break
            if len(parts) == 1:
                x = parts[0]
                return x if x.is_contiguous() else x.contiguous()
            return torch.cat(parts, dim=-1)
        x = self.concat_taps(taps)[:, start:end]
        return x if x.is_contiguous() else x.contiguous()

    def context_fc_out(self, taps):
        """``fc(concat(taps))``; under TP4 each rank multiplies its K shard
        of the weight and ``RowParallelLinear`` reduces the partial outputs
        over the TP group. Other TP sizes keep the base replicated path."""
        if not self._fc_row_sharded:
            return super().context_fc_out(taps)
        return linear_out(self.fc(self._fc_input(taps)))

    def write_context_kv(
        self, taps, positions, slot_mapping=None, pcp_num_tokens=None
    ) -> None:
        # Verify rows reach `mtp_k` past the request's last token, so past the
        # rope cache near `max_model_len` (`_check_rope_covers`). Out of place:
        # `positions` is the target's.
        super().write_context_kv(
            taps,
            positions.clamp(max=self._rope_max_row),
            slot_mapping,
            pcp_num_tokens,
        )

    # -- DSparkDraftModel contract ----------------------------------------

    def rope_positions(self, positions):
        # Block positions run T past `max_model_len`, so they pass the cache in
        # the last T of a max-length context, whose drafts cannot be verified
        # anyway (`_check_rope_covers`).
        return positions.clamp(max=self._rope_max_row)

    # -- lossless sampling contract ---------------------------------------

    def lossless_num_q_candidates(self) -> int:
        """Each q row stores the selector's top_k candidates (16): the
        verify's scratch and builds are sized for that width."""
        return int(self.candidate_selector.top_k)

    def lossless_draft_unsupported(self, device) -> str | None:
        """The candidate selector needs a positive power-of-two top_k and
        codebooks shaped [vocab_size, state_rank] with a power-of-two rank: the
        sampled walk is the fused kernel alone (`allocate_lossless_work` checks
        its dtype once the weights are loaded)."""
        sel = self.candidate_selector
        k = int(sel.top_k)
        if k < 1:
            return f"candidate_selector top_k={k} must be positive"
        pred, succ = sel.predecessor_codebook, sel.successor_codebook
        if (
            pred.dim() != 2
            or succ.dim() != 2
            or pred.shape[1] != succ.shape[1]
            or pred.shape[1] < 1
            or int(pred.shape[0]) != int(self.vocab_size)
            or int(succ.shape[0]) != int(self.vocab_size)
        ):
            return (
                "candidate_selector codebooks must be [vocab_size, state_rank], "
                f"got {tuple(pred.shape)} and {tuple(succ.shape)}"
            )
        rank = int(pred.shape[1])
        if (k & (k - 1)) != 0 or (rank & (rank - 1)) != 0:
            return (
                f"candidate_selector top_k={k} and state_rank={rank} must be "
                "powers of two"
            )
        return None

    def lossless_sample_shard(self) -> None:
        """The candidate-selector walk scores the gathered LM head, not a
        vocab shard: the whole-vocab op (no work buffers, no race)."""

    def allocate_lossless_work(
        self, owner, max_bs, vocab_size, logits_dtype, device, shard
    ):
        """The candidate-selector walk needs no preallocated op work: its q
        rows are written by `candidate_walk_sampled` on the bound store. The
        eager `CandidateSelector.sample_path` syncs the host per position and
        cannot be recorded in the block graph, so the loaded codebooks must
        take the fused walk."""
        reason = self.candidate_selector.fused_walk_unsupported()
        if reason is not None:
            raise ValueError(
                f"ATOM_SPEC_LOSSLESS_SAMPLING needs the fused candidate walk: {reason}"
            )
        return ()
