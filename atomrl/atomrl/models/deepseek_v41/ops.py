# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""PyTorch versions of the DeepSeek-V4.1 inference kernels the backbone depends on.

The released `inference/kernel.py` is tilelang. These follow its arithmetic step by step (fp32
compute, the same scale rounding, the same clamps) so that a model built on them can be checked
against the released reference, and so that the trainer can reproduce the rollout's activation
quantization as fake quantization with a straight-through gradient.
"""

from __future__ import annotations

import contextlib
from functools import lru_cache

import torch
from torch import Tensor
from torch.utils.checkpoint import checkpoint

FP8_MAX = 448.0
FP4_MAX = 6.0
_E2M1_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def pow2_ceil(x: Tensor) -> Tensor:
    """2 ** ceil(log2(x)) for positive normal fp32 x, as the kernels' exponent-bit trick computes
    it: an exact power of two stays put, anything else rounds up to the next one."""
    mantissa, exponent = torch.frexp(
        x
    )  # x = mantissa * 2**exponent, mantissa in [0.5, 1)
    exponent = torch.where(mantissa == 0.5, exponent - 1, exponent)
    return torch.ldexp(torch.ones_like(x), exponent)


def _groups(x: Tensor, block_size: int) -> Tensor:
    if x.size(-1) % block_size:
        raise ValueError(
            f"last dim {x.size(-1)} is not a multiple of the block size {block_size}"
        )
    return x.float().unflatten(-1, (-1, block_size))


def fp8_fake_quant(x: Tensor, block_size: int = 32, pow2_scale: bool = True) -> Tensor:
    """Block-wise E4M3 quantize-dequantize along the last dim (`act_quant(..., inplace=True)`).
    `pow2_scale` is the UE8M0 scale format: the scale rounds up to a power of two."""
    g = _groups(x, block_size)
    amax = g.abs().amax(dim=-1, keepdim=True).clamp_min(1e-4)
    scale = pow2_ceil(amax / FP8_MAX) if pow2_scale else amax / FP8_MAX
    q = (g / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).float()
    return (q * scale).flatten(-2).to(x.dtype)


@lru_cache(8)
def _e2m1_grid(device: torch.device) -> tuple[Tensor, Tensor]:
    """The non-negative E2M1 values and the midpoints between them, on `device`."""
    # an inference tensor could not be used by a later forward that autograd records
    with torch.inference_mode(False):
        grid = torch.tensor(_E2M1_GRID, dtype=torch.float32, device=device)
        return grid, (grid[1:] + grid[:-1]) / 2


def round_e2m1(x: Tensor) -> Tensor:
    """Round fp32 values already inside [-6, 6] to the nearest E2M1 value, ties to even."""
    grid, mids = _e2m1_grid(x.device)
    a = x.abs()
    idx = torch.bucketize(a, mids)  # a == mids[k] lands on k, i.e. rounds down
    at_tie = a == mids[idx.clamp(max=mids.numel() - 1)]
    # grid points with an even mantissa are 0, 1, 2, 4 (indices 0, 2, 4, 6): ties at odd k go up
    idx = idx + (at_tie & (idx % 2 == 1)).long()
    return torch.copysign(grid[idx], x)


def fp4_fake_quant(
    x: Tensor, block_size: int = 32, scale_format: str = "e8m0"
) -> Tensor:
    """Block-wise E2M1 quantize-dequantize along the last dim (`fp4_act_quant(..., inplace=True)`).
    `e8m0`: power-of-two scales (MXFP4, the indexer). `e4m3`: E4M3 scales, used for the compressed
    KV with 16-element blocks."""
    g = _groups(x, block_size)
    amax = g.abs().amax(dim=-1, keepdim=True)
    if scale_format == "e4m3":
        scale = (
            (amax.clamp_min(FP4_MAX * 2.0**-9) / FP4_MAX)
            .to(torch.float8_e4m3fn)
            .float()
        )
    elif scale_format == "e8m0":
        scale = pow2_ceil(amax.clamp_min(FP4_MAX * 2.0**-126) / FP4_MAX)
    else:
        raise ValueError(f"unknown FP4 scale format {scale_format!r}")
    q = round_e2m1((g / scale).clamp(-FP4_MAX, FP4_MAX))
    return (q * scale).flatten(-2).to(x.dtype)


def straight_through(x: Tensor, quantized: Tensor) -> Tensor:
    """Forward the quantized value, backward the identity (quantization-aware training)."""
    return x + (quantized - x).detach()


class QLinear(torch.nn.Linear):
    """A bias-free linear layer the release stores in FP8 or FP4. The release's GEMMs take its input
    quantized to FP8 (E4M3, a power-of-two scale per 32 inputs: `linear` in `inference/model.py`);
    with `act_fp8` that is reproduced as fake quantization with a straight-through gradient.
    """

    def __init__(
        self, in_features: int, out_features: int, *, act_fp8: bool = False, **kwargs
    ):
        super().__init__(in_features, out_features, bias=False, **kwargs)
        self.act_fp8 = act_fp8

    def forward(self, x: Tensor) -> Tensor:
        if self.act_fp8:
            x = straight_through(x, fp8_fake_quant(x.detach(), 32, pow2_scale=True))
        return torch.nn.functional.linear(x, self.weight)


class _GatherRows(torch.autograd.Function):
    """`kv[batch, idx]`, whose backward adds the kv gradient up with atomics. The backward of the
    indexing is an accumulating index_put, which on the GPU always sorts the indices and adds the
    repeats of each one after another; a kv row is read by most queries, and at 2K positions that
    was 73% of the GPU time of a V4.1 update. `index_add_` uses atomics once torch's deterministic
    mode is off around it. Only the rounding of that sum depends on the order; the forward stays
    deterministic, as does every other op."""

    @staticmethod
    def forward(ctx, kv: Tensor, batch: Tensor, idx: Tensor) -> Tensor:
        ctx.save_for_backward(batch, idx)
        ctx.kv_shape = kv.shape
        return kv[batch, idx]

    @staticmethod
    def backward(ctx, grad: Tensor):
        batch, idx = ctx.saved_tensors
        b, n, d = ctx.kv_shape
        out = grad.new_zeros(b * n, d)
        mode, warn_only = (
            torch.are_deterministic_algorithms_enabled(),
            torch.is_deterministic_algorithms_warn_only_enabled(),
        )
        torch.use_deterministic_algorithms(False)
        try:
            out.index_add_(0, (batch * n + idx).reshape(-1), grad.reshape(-1, d))
        finally:
            torch.use_deterministic_algorithms(mode, warn_only=warn_only)
        return out.view(b, n, d), None, None


# This and the switches below are for a trainer to set before it builds the model.
DETERMINISTIC_KV_GRAD = False

# Some ROCm torch builds (2.10.0+rocm7.2.4) pick among equal values differently from one call to the
# next, which makes the expert routing and the sparse-attention selection nondeterministic. Where
# fewer than k scores are finite the selection takes -inf ones too, and which it takes changes the
# logits: the reference model picks them as torch.topk does.
STABLE_TOPK = True


def topk(x: Tensor, k: int, dim: int = -1, sorted: bool = True):
    """`torch.topk` of the largest ``k``, with equal values going to the lowest index under
    `STABLE_TOPK` (the result is then always sorted)."""
    if not STABLE_TOPK:
        return torch.topk(x, k, dim=dim, sorted=sorted)
    values, indices = torch.sort(x, dim=dim, descending=True, stable=True)
    return torch.return_types.topk(
        (values.narrow(dim, 0, k), indices.narrow(dim, 0, k))
    )


@contextlib.contextmanager
def stable_torch_topk():
    """`torch.topk` behaves as `topk` inside the block, for code that calls it itself (Megatron's
    router)."""
    if not STABLE_TOPK:
        yield
        return
    original = torch.topk

    def largest_first(input, k, dim=-1, largest=True, sorted=True, **kwargs):
        if not largest or kwargs:
            return original(input, k, dim=dim, largest=largest, sorted=sorted, **kwargs)
        return topk(input, k, dim=dim)

    torch.topk = largest_first
    try:
        yield
    finally:
        torch.topk = original


def gather_rows(kv: Tensor, batch: Tensor, idx: Tensor) -> Tensor:
    if DETERMINISTIC_KV_GRAD:
        return kv[batch, idx]
    return _GatherRows.apply(kv, batch, idx)


SPARSE_ATTENTION_QUERY_CHUNK = 1024

# The fp32 projections whose operands are bf16 values (the compressor's, of a bf16 activation by the
# release's bf16 weights) run as bf16 GEMMs that accumulate and return fp32 -- ATOM runs them in
# bf16 too.
BF16_GEMM = False


def linear_f32(x: Tensor, weight: Tensor) -> Tensor:
    """`F.linear(x.float(), weight.float())`, for x and weight that hold bf16 values."""
    if BF16_GEMM:
        from atomrl.utils.torch_functional import linear_bf16_f32

        return linear_bf16_f32(x, weight)
    return torch.nn.functional.linear(x.float(), weight.float())


# "atom" runs the log-prob forward (`forward_only`, no autograd: the old-policy log-probs) through
# the BF16 sparse-attention kernel ATOM prefills with; its P is rounded to BF16 before P.V, where
# this module stays in fp32. An update's forward keeps this module's attention: under a reentrant
# checkpoint it runs without autograd too, and its backward recomputes with this one.
LOGPROB_ATTENTION = "reference"
_FORWARD_ONLY = False
# What the current `forward_only` block keeps between its forwards (the packed hc_fn weights); it is
# dropped when the block ends.
FORWARD_ONLY_CACHE: dict = {}

# "atom" runs a log-prob forward's hyper-connection seams (the owed post, the mixes and Sinkhorn,
# the collapse with the carried pre-mix and the sublayer's input RMSNorm) as ATOM's delayed-mHC
# kernel, one launch a seam, where this module takes ~100. Only a forward nothing differentiates
# takes it, as `LOGPROB_ATTENTION`.
LOGPROB_MHC = "reference"


def fused_mhc_active() -> bool:
    return LOGPROB_MHC == "atom" and _FORWARD_ONLY and not torch.is_grad_enabled()


def _atom_mhc_seam():
    """ATOM's `(pre_delayed, pack_mhc_fn)`: the seam and the packing of its hc_fn."""
    from atom.model_ops.deepseek_v41.mhc_pre_delayed import pack_mhc_fn, pre_delayed

    return pre_delayed, pack_mhc_fn


# The sparse attention, forward and backward, runs through AITER's fused kernels
# (`lumen.kernels.dsv41.sparse_attention`; P rounded to bf16 before P.V, as ATOM's kernel does)
# instead of this module's fp32 gather. A log-prob forward still takes ATOM's kernel when
# `LOGPROB_ATTENTION` says so.
SPARSE_ATTENTION_KERNEL = False

# The hyper-connections (hc_pre with the mixes and Sinkhorn of the same residual, hc_post), forward
# and backward, run through AITER's fused kernels (`lumen.kernels.dsv41.mhc`) instead of ~100 small
# ops a call. A log-prob forward through ATOM's seams (`LOGPROB_MHC`) takes only each layer's last
# hc_post, the one after the FFN, through them.
MHC_KERNEL = False


@contextlib.contextmanager
def forward_only(enabled: bool):
    """What runs inside computes a result nothing differentiates (the model is in eval mode)."""
    global _FORWARD_ONLY, FORWARD_ONLY_CACHE
    previous = _FORWARD_ONLY, FORWARD_ONLY_CACHE
    _FORWARD_ONLY, FORWARD_ONLY_CACHE = enabled, {}
    try:
        yield
    finally:
        _FORWARD_ONLY, FORWARD_ONLY_CACHE = previous


def _atom_sparse_attention_kernel():
    from atom.model_ops.v4_kernels.paged_2src import sparse_attn_v4_paged_2src

    return sparse_attn_v4_paged_2src


def sparse_attention_csr(
    q: Tensor,
    kv: Tensor,
    attn_sink: Tensor,
    topk_idxs: Tensor,
    softmax_scale: float,
    kernel,
) -> Tensor:
    """`sparse_attention` through a kernel with ATOM's interface: the queries as [B*S, H, D], the
    KV rows of every sequence as one pool, each query's valid slots as a CSR list into it, and an
    empty second source. The list holds no -1: ATOM's fast path (D = 512, more than 16 slots a
    query) masks by the row length alone and would read pool[-1]."""
    b, s, h, d = q.shape
    n = kv.size(1)
    valid = topk_idxs >= 0
    offset = (torch.arange(b, device=kv.device) * n).view(b, 1, 1)
    indices = (topk_idxs + offset)[valid].to(torch.int32)
    indptr = torch.zeros(b * s + 1, device=kv.device, dtype=torch.int32)
    indptr[1:] = valid.reshape(b * s, -1).sum(-1).cumsum(0)
    pool = kv.reshape(b * n, d).to(torch.bfloat16).contiguous()
    out = kernel(
        q.reshape(b * s, h, d).to(torch.bfloat16).contiguous(),
        pool,
        indices,
        indptr,
        pool[:1],
        indices[:0],
        torch.zeros_like(indptr),
        attn_sink.float(),
        softmax_scale,
    )
    return out.view(b, s, h, d).to(q.dtype)


def sparse_attention(
    q: Tensor, kv: Tensor, attn_sink: Tensor, topk_idxs: Tensor, softmax_scale: float
) -> Tensor:
    """Shared-KV sparse attention with a per-head sink logit (`sparse_attn`).

    q [B, S, H, D], kv [B, N, D], attn_sink [H] (fp32, a raw logit, not scaled), topk_idxs
    [B, S, T] int with -1 for an empty slot. Each query attends to the gathered kv rows plus the
    sink; a row with no valid slot outputs 0. Computed in fp32 by gathering, so a repeated index
    counts twice, as in the kernel.

    A query reads only its own row of `topk_idxs`, so this runs over chunks of
    `SPARSE_ATTENTION_QUERY_CHUNK` queries, each recomputed in backward: what autograd holds is
    one chunk's gathered rows (fp32 [chunk, T, D]), not the sequence's.
    """
    if LOGPROB_ATTENTION == "atom" and _FORWARD_ONLY and not torch.is_grad_enabled():
        return sparse_attention_csr(
            q, kv, attn_sink, topk_idxs, softmax_scale, _atom_sparse_attention_kernel()
        )
    if SPARSE_ATTENTION_KERNEL:
        from atomrl.lumen.kernels.dsv41 import sparse_attention as kernels

        return kernels.sparse_attention(q, kv, attn_sink, topk_idxs, softmax_scale)
    s, chunk = q.size(1), SPARSE_ATTENTION_QUERY_CHUNK
    if s <= chunk:
        return _sparse_attention(q, kv, attn_sink, topk_idxs, softmax_scale)
    # every chunk adds to the kv gradient: summed in fp32 and rounded once, not per chunk
    kv = kv.float()
    parts = []
    for start in range(0, s, chunk):
        args = (
            q[:, start : start + chunk],
            kv,
            attn_sink,
            topk_idxs[:, start : start + chunk],
            softmax_scale,
        )
        if torch.is_grad_enabled():
            parts.append(checkpoint(_sparse_attention, *args, use_reentrant=False))
        else:
            parts.append(_sparse_attention(*args))
    return torch.cat(parts, dim=1)


def _sparse_attention(
    q: Tensor, kv: Tensor, attn_sink: Tensor, topk_idxs: Tensor, softmax_scale: float
) -> Tensor:
    b, s, h, d = q.shape
    valid = topk_idxs >= 0
    idx = topk_idxs.clamp_min(0).long()
    # whole rows by index, not `gather` over every element: deterministic mode turns gather's
    # backward into an index_put with an int64 index per element (~20 GB at 16K positions)
    batch = torch.arange(b, device=kv.device).unsqueeze(1)
    rows = gather_rows(kv.float(), batch, idx.reshape(b, -1)).reshape(b, s, -1, d)
    scores = torch.einsum("bshd,bstd->bsht", q.float(), rows) * softmax_scale
    scores = scores.masked_fill(~valid.unsqueeze(2), float("-inf"))
    sink = attn_sink.float().view(1, 1, h, 1).expand(b, s, h, 1)
    probs = torch.cat([scores, sink], dim=-1).softmax(dim=-1)[..., :-1]
    return torch.einsum("bsht,bstd->bshd", probs, rows).to(q.dtype)


# Set by `compile_hc_split`: the hyper-connection split, a Sinkhorn of ~110 kernels on [.., 4, 4] a
# call, compiled into a few.
_HC_SPLIT_COMPILED = None


def compile_hc_split(enabled: bool) -> None:
    global _HC_SPLIT_COMPILED
    if not enabled:
        _HC_SPLIT_COMPILED = None
        return
    import os

    import torch._dynamo

    # The launchers set TORCHDYNAMO_DISABLE=1 process-wide, which FSDP2 actors need and this one does
    # not. Dynamo reads it into its config at import and again when torch.compile wraps a function.
    torch._dynamo.config.disable = False
    previous = os.environ.get("TORCHDYNAMO_DISABLE")
    os.environ["TORCHDYNAMO_DISABLE"] = "0"
    try:
        _HC_SPLIT_COMPILED = torch.compile(_hc_split_sinkhorn, dynamic=True)
    finally:
        if previous is None:
            del os.environ["TORCHDYNAMO_DISABLE"]
        else:
            os.environ["TORCHDYNAMO_DISABLE"] = previous


def hc_split_sinkhorn(
    mixes: Tensor,
    hc_scale: Tensor,
    hc_base: Tensor,
    hc_mult: int = 4,
    sinkhorn_iters: int = 20,
    eps: float = 1e-6,
) -> tuple[Tensor, Tensor, Tensor]:
    """Split one hyper-connection projection into pre [.., hc], post [.., hc] and a doubly
    stochastic comb [.., hc, hc] (`hc_split_sinkhorn`), in fp32."""
    fn = _HC_SPLIT_COMPILED or _hc_split_sinkhorn
    return fn(mixes, hc_scale, hc_base, hc_mult, sinkhorn_iters, eps)


def _hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult, sinkhorn_iters, eps):
    m = mixes.float()
    hc = hc_mult
    pre = torch.sigmoid(m[..., :hc] * hc_scale[0] + hc_base[:hc]) + eps
    post = 2 * torch.sigmoid(m[..., hc : 2 * hc] * hc_scale[1] + hc_base[hc : 2 * hc])
    comb = (m[..., 2 * hc :] * hc_scale[2] + hc_base[2 * hc :]).unflatten(-1, (hc, hc))
    comb = comb.softmax(dim=-1) + eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    return pre, post, comb
