"""AITER FlyDSL GDN kernels and the policy that picks them.

Native ATOM and the SGLang/RTP-LLM plugins use these kernels for
Qwen3.8-Flash-Next. Decode updates the pool in place through a logical KV view of
VK storage; prefill gathers its initial states into FP32 VK in one launch. No
per-token state packing, pool-wide transpose, or device-to-host synchronization
is required.

For Qwen3-Next/Qwen3.5, vLLM binds only `flydsl_gdr_decode` through
`select_vllm_decode` on its native VK state (`need_shuffle_state=False`); it
does not use the native KV view or FlyDSL prefill.
"""

import functools
import logging
import os
from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from .chunk_o import chunk_fwd_o
from .l2norm import l2norm_fwd

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GDNFlyDSLPolicy:
    """Which GDN stages run FlyDSL for a layer; `decode` needs VK state storage.

    Native ATOM and the SGLang plugin reuse a fixed policy for the bound state;
    the RTP-LLM plugin resolves it on every forward.
    """

    prefill: bool = False
    decode: bool = False


@functools.cache
def _gpu_arch():
    from aiter.jit.utils.chip_info import get_gfx_runtime

    return get_gfx_runtime()


@functools.cache
def _validated_on_gfx942():
    # Measurement scope, not a kernel limit: aiter's FlyDSL GDN decode and
    # prefill (`gdn_prepare_flydsl_supported`) also run on gfx950.
    return _gpu_arch() == "gfx942"


def select_policy(*, allowed, replayssm, lossy_decode, state, activation_dtype):
    if not allowed:
        return GDNFlyDSLPolicy()
    # Read both switches before any gate, so an invalid value always raises.
    prefill_backend, decode_backend = backend("prefill"), backend("decode")
    prefill_wanted = prefill_backend != "triton"
    # The Triton ReplaySSM kernels, which `replayssm` stands for, address a
    # contiguous KV pool. Do not reinterpret it as VK even when K == V makes the
    # shape identical; keep decode original.
    decode_wanted = (
        not replayssm
        and decode_backend != "triton"
        and not lossy_decode
        and state.ndim == 4
        and state.shape[-2:] == (128, 128)
        and state.dtype in (torch.bfloat16, torch.float32)
        and activation_dtype == torch.bfloat16
    )
    # `_validated_on_gfx942` imports AITER, which needs HIP.
    if not (prefill_wanted or decode_wanted) or ops() is None:
        return GDNFlyDSLPolicy()
    # The ReplaySSM pool does not rule prefill out (prefill reads and writes the
    # state as logical KV), but under ReplaySSM it runs only on gfx942.
    prefill_enabled = prefill_wanted and (not replayssm or _validated_on_gfx942())
    decode_enabled = decode_wanted and _validated_on_gfx942()
    return GDNFlyDSLPolicy(prefill_enabled, decode_enabled)


@functools.cache
def _log_dispatch(stage):
    logger.info("Qwen4Exp GDN %s: using AITER FlyDSL", stage)


@functools.cache
def backend(stage, *, vllm=False):
    value = os.getenv(f"ATOM_GDN_{stage.upper()}_BACKEND")
    if value is None:
        # vLLM keeps its opt-in default. The old name is a vLLM-only alias;
        # an explicit common setting always takes precedence over it.
        if vllm:
            from atom.utils import envs

            value = "flydsl" if envs.ATOM_USE_FLYDSL_GDR else "triton"
        else:
            value = "auto"
    if value not in ("auto", "triton", "flydsl"):
        raise ValueError(f"Invalid ATOM GDN {stage} backend: {value}")
    return value


@functools.cache
def decode_op():
    if torch.version.hip is None:
        return None
    from aiter.ops.flydsl.linear_attention_kernels import flydsl_gdr_decode

    return flydsl_gdr_decode


def select_vllm_decode(
    *, head_k_dim, head_v_dim, activation_dtype, state_dtype, dt_bias_dtype, a_log_dtype
):
    """Bind the non-speculative vLLM decoder, whose allocator stores VK already.

    The model and Mamba cache config fix these dimensions and dtypes before the
    cache is allocated. vLLM's prefill and speculative paths stay on Triton.
    Unlike native's KV-view path, the existing vLLM route also serves gfx950.
    """
    if backend("decode", vllm=True) == "triton" or torch.version.hip is None:
        return None
    if (
        head_k_dim != 128
        or head_v_dim != 128
        or activation_dtype != torch.bfloat16
        or state_dtype not in (torch.bfloat16, torch.float32)
        or dt_bias_dtype != activation_dtype
        or a_log_dtype not in (torch.bfloat16, torch.float32)
    ):
        return None
    if _gpu_arch() not in ("gfx942", "gfx950"):
        return None
    # An eligible opt-in must resolve the dependency without hiding failure.
    # A decode-only consumer does not require the prefill kernels in ops().
    return decode_op()


@functools.cache
def ops():
    kernel = decode_op()
    if kernel is None:
        return None
    from aiter.ops.flydsl.linear_attention_prefill_kernels import (
        chunk_gated_delta_rule_fwd_h_flydsl_opt,
        gdn_prepare_flydsl_supported,
        gdn_prepare_fwd_flydsl,
    )
    from aiter.ops.prefill_batch_metadata import (
        build_gated_delta_rule_prefill_metadata,
    )

    return (
        kernel,
        gdn_prepare_fwd_flydsl,
        chunk_gated_delta_rule_fwd_h_flydsl_opt,
        build_gated_delta_rule_prefill_metadata,
        gdn_prepare_flydsl_supported,
    )


def build_prefill_metadata(lengths, cu_seqlens):
    if backend("prefill") == "triton" or ops() is None:
        return None
    lengths = tuple(int(n) for n in lengths)
    metadata = ops()[3](lengths, cu_seqlens=cu_seqlens, chunk_size=64)
    # Prepared once per scheduler step, shared by every layer. No device->host
    # length reads inside K1-K6 or per-layer schedule reconstruction.
    pairs = [(i, j) for i, n in enumerate(lengths) for j in range(triton.cdiv(n, 64))]
    chunks = torch.tensor(
        pairs, device=cu_seqlens.device, dtype=cu_seqlens.dtype
    ).reshape(-1, 2)
    return metadata, chunks


def prefill_supported(q, k, v, g, beta, metadata):
    return (
        backend("prefill") != "triton"
        and metadata is not None
        and ops() is not None
        and q.ndim == 4
        and q.shape == k.shape
        and q.shape[0] == 1
        and q.shape[1] > 0
        and q.dtype == k.dtype == v.dtype == torch.bfloat16
        and v.shape[:2] == q.shape[:2]
        and v.shape[-2] % q.shape[-2] == 0
        and g.shape == beta.shape == v.shape[:-1]
        and all(t.device == q.device for t in (k, v, g, beta))
        and ops()[4](k, v, BT=64)
    )


@triton.jit
def _prepare_prefill_state_kernel(
    pool,
    indices,
    valid,
    output,
    S0: tl.constexpr,
    SH: tl.constexpr,
    SK: tl.constexpr,
    SV: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    INDEXED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    seq = tl.program_id(0)
    x = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    slot = seq
    live = tl.full((), True, tl.int1)
    if INDEXED:
        slot = tl.load(indices + seq).to(tl.int64)
        live = tl.load(valid + seq)
    # Output is contiguous VK; source is a logical KV view with explicit strides.
    h = (x // (V * K)).to(tl.int64)
    v = ((x // K) % V).to(tl.int64)
    k = (x % K).to(tl.int64)
    offset = slot.to(tl.int64) * S0 + h * SH + k * SK + v * SV
    value = tl.load(pool + offset, (x < H * V * K) & live, other=0)
    tl.store(
        output + seq.to(tl.int64) * H * V * K + x, value.to(tl.float32), x < H * V * K
    )


def prepare_prefill_state(state, indices=None, has_initial_state=None):
    """Gather/zero/cast a logical KV pool into FP32 VK in one GPU launch.

    Live indices must address valid pool slots, as for the original gather.
    Cold rows are masked loads, not NaN-prone multiplication by zero.
    """
    if state.ndim != 4 or state.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("Expected a BF16/FP32 [slots,H,K,V] state tensor")
    if (indices is None) != (has_initial_state is None):
        raise ValueError("indices and has_initial_state must be supplied together")
    if indices is not None and (
        indices.ndim != 1
        or has_initial_state.shape != indices.shape
        or indices.dtype not in (torch.int32, torch.int64)
        or has_initial_state.dtype != torch.bool
        or not indices.is_contiguous()
        or not has_initial_state.is_contiguous()
        or indices.device != state.device
        or has_initial_state.device != state.device
    ):
        raise ValueError("Expected same-device contiguous indices and boolean flags")
    n = state.shape[0] if indices is None else indices.numel()
    _, h, k, v = state.shape
    output = torch.empty((n, h, v, k), device=state.device, dtype=torch.float32)
    if n:
        _prepare_prefill_state_kernel[(n, triton.cdiv(h * k * v, 1024))](
            state,
            indices,
            has_initial_state,
            output,
            *state.stride(),
            h,
            k,
            v,
            indices is not None,
            1024,
        )
    return output


def prefill(
    q,
    k,
    v,
    g,
    beta,
    initial_state,
    cu_seqlens,
    metadata,
    keep_intermediate_states=False,
    *,
    state_indices=None,
    has_initial_state=None,
    snapshot_layout="kv",
    use_qk_l2norm_in_kernel=True,
):
    """Return token-major output, FP32 final KV state and optional BF16 h.

    The default KV snapshot keeps the public contract -- ``[B, NT, H, K, V]``,
    one row per chunk boundary -- as a view over the kernel's VK storage, like
    the final state; consumers address it by its strides. RTP's own checkpoint
    writer (``install_rtp_native_prefill_snapshot``) requests the VK tensor
    itself; the shared ``write_state_checkpoints`` must get the default KV view.
    """
    if snapshot_layout not in ("kv", "vk"):
        raise ValueError(f"Unsupported GDN snapshot layout: {snapshot_layout}")
    if not prefill_supported(q, k, v, g, beta, metadata):
        raise ValueError("Unsupported AITER FlyDSL prefill shape/metadata")
    _log_dispatch("prefill K1-K5 (ATOM K6)")
    schedule, chunks = metadata
    q, k = q.contiguous(), k.contiguous()
    if use_qk_l2norm_in_kernel:
        q, k = l2norm_fwd(q), l2norm_fwd(k)
    w, u, gc = ops()[1](
        k=k,
        v=v.contiguous(),
        g=g.contiguous(),
        beta=beta.contiguous(),
        cu_seqlens=cu_seqlens,
        BT=64,
        use_exp2=True,
        prefill_metadata=schedule,
    )
    # Baseline accumulates and returns FP32 final state, but snapshots are BF16.
    h0 = prepare_prefill_state(initial_state, state_indices, has_initial_state)
    h, vn, ht = ops()[2](
        k=k,
        w=w,
        u=u,
        g=gc,
        initial_state=h0,
        output_final_state=True,
        chunk_size=64,
        cu_seqlens=cu_seqlens,
        state_dtype=torch.float32,
        snapshot_dtype=torch.bfloat16,
        use_exp2=True,
        g_head_major=True,
        bf16_convert_trunc=False,
        prefill_metadata=schedule,
    )
    output = chunk_fwd_o(
        q, k, vn, h, gc, cu_seqlens=cu_seqlens, head_major_vk=True, chunk_indices=chunks
    )
    snapshots = None
    if keep_intermediate_states:
        snapshots = h if snapshot_layout == "vk" else h.transpose(-1, -2)
    return output, ht.transpose(-1, -2), snapshots


def decode_supported(q, k, v, a, b, state, A_log, dt_bias, reads, writes):
    if backend("decode") == "triton" or ops() is None:
        return False
    if q.ndim != 4 or q.shape[0] != 1 or q.shape[1] == 0:
        return False
    batch, hk, dim = q.shape[1:]
    if (
        k.shape != q.shape
        or v.shape[:2] != q.shape[:2]
        or dim != 128
        or v.shape[-1] != 128
    ):
        return False
    hv = v.shape[-2]
    return (
        q.is_cuda
        and hv % hk == 0
        and q.dtype == torch.bfloat16
        and all(t.dtype == q.dtype for t in (k, v, a, b, dt_bias))
        and a.shape == b.shape == (batch, hv)
        and state.shape[1:] == (hv, 128, 128)
        and state.stride()[1:] == (128 * 128, 1, 128)
        and state.dtype in (torch.float32, torch.bfloat16)
        and A_log.shape == dt_bias.shape == (hv,)
        and A_log.dtype in (torch.float32, torch.bfloat16)
        and all(
            t is not None and t.device == q.device
            for t in (k, v, a, b, state, A_log, dt_bias, reads, writes)
        )
        and reads.shape == writes.shape == (batch,)
        and reads.dtype == writes.dtype == torch.int32
        and reads.is_contiguous()
        and writes.is_contiguous()
        and q.stride(-1) == k.stride(-1) == 1
        and _validated_on_gfx942()
    )


def decode(q, k, v, a, b, state, A_log, dt_bias, reads, writes, out=None):
    """Fused gating/normalization/recurrence, zero-copy logical KV state view.

    `out` receives the result directly when it is contiguous, has shape
    `[batch, hv, 128]`, and has the same dtype as `q`. Otherwise the result
    is returned in a newly allocated buffer.
    """
    if not decode_supported(q, k, v, a, b, state, A_log, dt_bias, reads, writes):
        raise ValueError("Unsupported AITER FlyDSL decode inputs")
    _log_dispatch("decode (zero-copy VK state)")
    batch, hv = v.shape[1:3]
    # The kernel writes every row, zeroing the negative-index padding rows.
    if (
        out is not None
        and out.is_contiguous()
        and out.shape == (batch, hv, 128)
        and out.dtype == q.dtype
    ):
        output = out.view(batch, 1, hv, 128)
    else:
        output = torch.empty((batch, 1, hv, 128), device=q.device, dtype=q.dtype)
    ops()[0](
        query=q.transpose(0, 1),
        key=k.transpose(0, 1),
        value=v.transpose(0, 1),
        a=a.unsqueeze(1),
        b=b.unsqueeze(1),
        dt_bias=dt_bias,
        A_log=A_log,
        indices=writes,
        read_indices=reads,
        write_indices=writes,
        state=state.transpose(-1, -2),
        out=output,
        use_qk_l2norm=True,
        need_shuffle_state=False,
    )
    return output.transpose(0, 1), state
