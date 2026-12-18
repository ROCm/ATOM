# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Songlin Yang, Yu Zhang
#
# This file contains code copied from the flash-linear-attention project.
# The original source code was licensed under the MIT license and included
# the following copyright notice:
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang

import torch
import triton
import triton.language as tl

from .op import zero_pad_output
from .utils import is_validated_amd_wave32


@triton.heuristics(
    {
        "USE_INITIAL_STATE": lambda args: args["h0"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        "IS_CONTINUOUS_BATCHING": lambda args: args["ssm_state_indices"] is not None,
        "IS_SPEC_DECODING": lambda args: args["num_accepted_tokens"] is not None,
        "USE_LOWER_BOUND": lambda args: args["lower_bound"] is not None,
    }
)
@triton.jit(do_not_specialize=["N", "T"])
def fused_sigmoid_gating_delta_rule_update_kernel(
    A_log,
    a,
    b,
    dt_bias,
    beta,
    threshold,
    lower_bound,
    q,
    k,
    v,
    o,
    h0,
    ht,
    cu_seqlens,
    ssm_state_indices,
    ssm_state_indices_in,
    num_accepted_tokens,
    scale,
    N: tl.int64,  # num of sequences
    T: tl.int64,  # num of tokens
    B: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    stride_q_token,
    stride_k_token,
    stride_v_token,
    stride_a_token,
    stride_b_token,
    stride_init_state_token: tl.constexpr,
    stride_final_state_token: tl.constexpr,
    stride_indices_seq: tl.constexpr,
    stride_indices_tok: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,  # whether to use initial state
    INPLACE_FINAL_STATE: tl.constexpr,  # whether to store final state inplace
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    IS_CONTINUOUS_BATCHING: tl.constexpr,
    IS_SPEC_DECODING: tl.constexpr,
    IS_KDA: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    IS_STRIDED_QKV: tl.constexpr = False,
):
    i_k, i_v, i_nh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)
    if IS_VARLEN:
        bos, eos = (
            tl.load(cu_seqlens + i_n).to(tl.int64),
            tl.load(cu_seqlens + i_n + 1).to(tl.int64),
        )
        all = T
        T = eos - bos
    else:
        bos, eos = i_n * T, i_n * T + T
        all = B * T

    if T == 0:
        # no tokens to process for this sequence
        return

    o_k = i_k * BK + tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)

    if IS_STRIDED_QKV:
        p_q = q + bos * stride_q_token + i_h * K + o_k
        p_k = k + bos * stride_k_token + i_h * K + o_k
        p_v = v + bos * stride_v_token + i_hv * V + o_v
    else:
        p_q = q + (bos * H + i_h) * K + o_k
        p_k = k + (bos * H + i_h) * K + o_k
        p_v = v + (bos * HV + i_hv) * V + o_v

    p_A_log = A_log + i_hv
    if not IS_KDA:
        p_a = a + bos * stride_a_token + i_hv
        p_dt_bias = dt_bias + i_hv
    else:
        p_a = a + (bos * HV + i_hv) * K + o_k
        p_dt_bias = dt_bias + i_hv * K + o_k

    p_b = b + bos * stride_b_token + i_hv
    p_o = o + ((i_k * all + bos) * HV + i_hv) * V + o_v

    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_v[:, None] & mask_k[None, :]

    b_h = tl.zeros([BV, BK], dtype=tl.float32)
    if USE_INITIAL_STATE:
        if IS_CONTINUOUS_BATCHING:
            if IS_SPEC_DECODING:
                i_t = tl.load(num_accepted_tokens + i_n).to(tl.int64) - 1
            else:
                i_t = 0
            # Load the read-side state index and check for PAD_SLOT_ID (-1)
            state_idx = tl.load(
                ssm_state_indices_in + i_n * stride_indices_seq + i_t
            ).to(tl.int64)
            # A padded row owns no state, but consumers read all of its output.
            if state_idx < 0:
                zero_pad_output(p_o, T, mask_v, HV * V)
                return
            p_h0 = h0 + state_idx * stride_init_state_token
        else:
            p_h0 = h0 + bos * HV * V * K
        p_h0 = p_h0 + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
        b_h += tl.load(p_h0, mask=mask_h, other=0).to(tl.float32)

    for i_t in range(0, T):
        b_q = tl.load(p_q, mask=mask_k, other=0).to(tl.float32)
        b_k = tl.load(p_k, mask=mask_k, other=0).to(tl.float32)
        b_v = tl.load(p_v, mask=mask_v, other=0).to(tl.float32)
        b_b = tl.load(p_b).to(tl.float32)

        # If the model is loaded in fp16, without the .float() here, A might be -inf
        x = tl.load(p_a).to(tl.float32) + tl.load(p_dt_bias).to(tl.float32)
        b_A = tl.load(p_A_log).to(tl.float32)
        if USE_LOWER_BOUND:
            # Kimi-KDA lower-bounded sigmoid gate (matches fla
            # fused_recurrent_kda's USE_LOWER_BOUND branch): the per-channel
            # decay is `lower_bound * sigmoid(exp(A_log) * (a + dt_bias))`,
            # keeping the log-decay bounded in `(lower_bound, 0)` rather than
            # the unbounded `-exp(A) * softplus(.)` used by GDN.
            b_g = lower_bound * tl.sigmoid(tl.exp(b_A) * x)
        else:
            softplus_x = tl.where(
                beta * x <= threshold, (1 / beta) * tl.log(1 + tl.exp(beta * x)), x
            )
            b_g = -tl.exp(b_A) * softplus_x

        # compute beta_output = sigmoid(b)
        b_beta = tl.sigmoid(b_b.to(tl.float32))

        if USE_QK_L2NORM_IN_KERNEL:
            b_q = b_q * (tl.rsqrt(tl.sum(b_q * b_q) + 1e-6))
            b_k = b_k * (tl.rsqrt(tl.sum(b_k * b_k) + 1e-6))
        b_q = b_q * scale
        # [BV, BK]
        if not IS_KDA:
            b_h *= tl.exp(b_g)
        else:
            b_h *= tl.exp(b_g[None, :])
        # [BV]
        b_v -= tl.sum(b_h * b_k[None, :], 1)
        b_v *= b_beta
        # [BV, BK]
        b_h += b_v[:, None] * b_k[None, :]
        # [BV]
        b_o = tl.sum(b_h * b_q[None, :], 1)
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)

        # keep the states for multi-query tokens
        if INPLACE_FINAL_STATE:
            # Load state index and check for PAD_SLOT_ID (-1)
            final_state_idx = tl.load(
                ssm_state_indices + i_n * stride_indices_seq + i_t
            ).to(tl.int64)
            # Only store if state index is valid (not PAD_SLOT_ID)
            if final_state_idx >= 0:
                p_ht = ht + final_state_idx * stride_final_state_token
                p_ht = p_ht + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
                tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=mask_h)
        else:
            p_ht = ht + (bos + i_t) * stride_final_state_token
            p_ht = p_ht + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
            tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=mask_h)

        # Update pointers for next timestep
        if IS_STRIDED_QKV:
            p_q += stride_q_token
            p_k += stride_k_token
            p_v += stride_v_token
        else:
            p_q += H * K
            p_k += H * K
            p_v += HV * V
        p_o += HV * V
        p_b += stride_b_token
        p_a += stride_a_token


def fused_sigmoid_gating_delta_rule_update(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    o: torch.Tensor | None = None,
    beta: float = 1.0,
    threshold: float = 20.0,
    scale: float = None,
    initial_state: torch.Tensor = None,
    inplace_final_state: bool = True,
    cu_seqlens: torch.LongTensor | None = None,
    ssm_state_indices: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = False,
    is_kda: bool = False,
    ssm_state_indices_in: torch.Tensor | None = None,
    lower_bound: float | None = None,
):
    """
    Fused triton implementation of sigmoid gating delta rule update.
    This function uses a single fused kernel that combines both sigmoid gating
    computation and the recurrent delta rule update for better performance.

    Gate variants:
      * lower_bound is None (default, GDN / Qwen3-Next): the log-decay is the
        unbounded `-exp(A_log) * softplus(a + dt_bias)`.
      * lower_bound set (Kimi-KDA): the log-decay is the lower-bounded
        `lower_bound * sigmoid(exp(A_log) * (a + dt_bias))`, matching fla's
        `fused_recurrent_kda` USE_LOWER_BOUND branch. Pair with is_kda=True so
        `a`/`dt_bias` are read as per-K-channel vectors (KDA's diagonal decay).
    """
    B, T, H, K, V = *k.shape, v.shape[-1]
    HV = v.shape[2]
    N = B if cu_seqlens is None else len(cu_seqlens) - 1
    # State-bandwidth bound: a 2-byte state wants twice the V per block to keep
    # the same bytes in flight (HV=12, K=V=128, N=64: 18.2 -> 16.1 us, while
    # fp32 goes 24.6 -> 25.2).
    is_wave32 = is_validated_amd_wave32()
    if is_wave32 and initial_state.element_size() <= 2:
        # Measured on gfx1201 (B=16, HV=32, K=V=128, BF16 state): BV=16, nw=4,
        # ns=1 cuts VGPR 136 -> 72 (0B scratch) and speeds up E2E 1.90x.
        bv_cap = 16
        num_stages = 1
        num_warps = 4
        extra_gdr_kwargs: dict = {}
    else:
        bv_cap = 64 if initial_state.element_size() <= 2 else 32
        num_stages = 1 if is_wave32 else 3
        num_warps = 4
        extra_gdr_kwargs = {"waves_per_eu": 2} if is_wave32 else {}
    BK, BV = triton.next_power_of_2(K), min(triton.next_power_of_2(V), bv_cap)
    NK, NV = triton.cdiv(K, BK), triton.cdiv(V, BV)
    assert NK == 1, "NK > 1 is not supported yet"

    if cu_seqlens is not None and q.shape[0] != 1:
        raise ValueError(
            f"The batch size is expected to be 1 rather than {q.shape[0]}"
            f" when using `cu_seqlens`. Please flatten variable-length"
            f" inputs before processing."
        )
    if scale is None:
        scale = k.shape[-1] ** -0.5
    else:
        assert scale > 0, "scale must be positive"

    if o is None:
        o = q.new_empty(NK, *v.shape)
    else:
        o = o.unsqueeze(0)
    if inplace_final_state:
        final_state = initial_state
    else:
        final_state = q.new_empty(T, HV, V, K, dtype=initial_state.dtype)

    stride_init_state_token = initial_state.stride(0)
    stride_final_state_token = final_state.stride(0)

    if ssm_state_indices is None:
        stride_indices_seq, stride_indices_tok = 1, 1
    elif ssm_state_indices.ndim == 1:
        stride_indices_seq, stride_indices_tok = ssm_state_indices.stride(0), 1
    else:
        stride_indices_seq, stride_indices_tok = ssm_state_indices.stride()
    # The initial state is read at `ssm_state_indices_in` (a state fork's
    # source) and written at `ssm_state_indices`; one set of strides serves
    # both, so the read side must be laid out exactly like the write side.
    if ssm_state_indices_in is None:
        ssm_state_indices_in = ssm_state_indices
    else:
        assert (
            ssm_state_indices is not None
            and ssm_state_indices_in.shape == ssm_state_indices.shape
            and ssm_state_indices_in.stride() == ssm_state_indices.stride()
        ), "ssm_state_indices_in must match ssm_state_indices in shape and stride"

    # On validated RDNA4 Wave32 (gfx1201), allow zero-copy strided q/k/v views
    # (e.g. torch.split from mixed_qkv). CDNA and other archs preserve exact
    # upstream .contiguous() + compile-time constant H*K / HV*V addressing
    # (IS_STRIDED_QKV=False) for zero CDNA runtime or codegen impact.
    if is_wave32:
        if (
            q.stride(-1) != 1
            or q.stride(-2) != K
            or (T > 1 and B > 1 and q.stride(0) != T * q.stride(1))
        ):
            q = q.contiguous()
        if (
            k.stride(-1) != 1
            or k.stride(-2) != K
            or (T > 1 and B > 1 and k.stride(0) != T * k.stride(1))
        ):
            k = k.contiguous()
        if (
            v.stride(-1) != 1
            or v.stride(-2) != V
            or (T > 1 and B > 1 and v.stride(0) != T * v.stride(1))
        ):
            v = v.contiguous()
        stride_q_token = q.stride(0) if T == 1 else q.stride(1)
        stride_k_token = k.stride(0) if T == 1 else k.stride(1)
        stride_v_token = v.stride(0) if T == 1 else v.stride(1)
        is_strided_qkv = not (
            stride_q_token == H * K
            and stride_k_token == H * K
            and stride_v_token == HV * V
        )
    else:
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        stride_q_token = H * K
        stride_k_token = H * K
        stride_v_token = HV * V
        is_strided_qkv = False

    grid = (NK, NV, N * HV)
    fused_sigmoid_gating_delta_rule_update_kernel[grid](
        A_log=A_log,
        a=a,
        b=b,
        dt_bias=dt_bias,
        beta=beta,
        threshold=threshold,
        lower_bound=lower_bound,
        q=q,
        k=k,
        v=v,
        o=o,
        h0=initial_state,
        ht=final_state,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=ssm_state_indices,
        ssm_state_indices_in=ssm_state_indices_in,
        num_accepted_tokens=num_accepted_tokens,
        scale=scale,
        N=N,
        T=T,
        B=B,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        stride_q_token=stride_q_token,
        stride_k_token=stride_k_token,
        stride_v_token=stride_v_token,
        # Per-token stride of `a`: GDN gate is [B, T, HV] (T stride = stride(-2));
        # KDA gate is per-K-channel [B, T, HV, K], so the token stride is stride(-3).
        stride_a_token=a.stride(-3) if is_kda else a.stride(-2),
        stride_b_token=b.stride(-2),
        stride_init_state_token=stride_init_state_token,
        stride_final_state_token=stride_final_state_token,
        stride_indices_seq=stride_indices_seq,
        stride_indices_tok=stride_indices_tok,
        INPLACE_FINAL_STATE=inplace_final_state,
        USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
        IS_KDA=is_kda,
        IS_STRIDED_QKV=is_strided_qkv,
        num_warps=num_warps,
        num_stages=num_stages,
        **extra_gdr_kwargs,
    )
    o = o.squeeze(0)
    return o, final_state
