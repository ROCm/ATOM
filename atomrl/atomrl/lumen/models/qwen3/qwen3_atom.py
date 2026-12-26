# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Qwen3 training forward on the kernels ATOM rollout runs (ATOMRL_CONSISTENT=1).

Every forward op is the aiter call ATOM makes for the same tensor, so the
trainer's logprob of a token equals the one rollout recorded:

- RMSNorm: ``rmsnorm2d_fwd``; the residual add rides into the next norm as
  ``rmsnorm2d_fwd_with_add``, as ATOM fuses it.
- q/k/v and gate/up: one GEMM on the concatenated weight, ATOM's
  ``qkv_proj``/``gate_up_proj`` shapes. BF16 linears run ``TunedGemm.mm``
  padded onto a reproducible row (:func:`stable_mm`); FP8 runs
  :mod:`atomrl.lumen.ops.gemm.fp8_dense`. ``lm_head`` stays BF16, as in ATOM.
- RoPE: aiter's cached neox rotary; activation: ``silu_and_mul``.

Attention is the packed q_len=1 path of ``engine/training/packing.py``.
Backwards are plain matmuls, PyTorch ops for ``silu_and_mul`` and RoPE, and
aiter's RMSNorm backward. Bit-for-bit agreement with rollout covers the forward
logprobs only. Gradients are not claimed to be bit-reproducible: they sum over
the micro-batch's tokens, so they depend on its size, and the attention
backward (``engine/training/packing.py``) is not a bitwise replay of the forward.

Qwen3-MoE blocks route with ``fused_route`` on gate logits from ``router_gemm``
(ATOMRL_BI_ROUTER_GEMM=1) or the BF16 linear above, and run the batch-invariant
experts of ``atomrl.moe`` (per_1x128 FP8 with ``fp8``), the kernels the patched
ATOM ``FusedMoE`` runs (``engine/alignment/align_moe.py``).
"""

from __future__ import annotations

import copy
import logging
import threading
import weakref

import torch
from aiter import rmsnorm2d_fwd, rmsnorm2d_fwd_with_add, silu_and_mul
from aiter.ops.triton.normalization.rmsnorm import _rmsnorm_backward
from aiter.rotary_embedding import _apply_rotary_emb, get_rope
from aiter.tuned_gemm import TunedGemm, get_GEMM_A16W16_config

from atomrl.lumen.ops import aligned_bf16
from atomrl.lumen.ops.gemm.fp8_dense import fp8_dense

logger = logging.getLogger(__name__)

# (M, N, K, bias, dtype) -> smallest M' >= M whose tuned row is OPUS or splitK <= 1,
# or M itself (with a warning) when none of the next 512 rows is.
_stable_m_cache: dict[tuple, int] = {}


def stable_mm(raw_mm, gemm, x, weight, bias=None, otype=None, out=None):
    """``raw_mm(gemm, x, weight, bias, otype=otype)`` with M padded to a splitK=1 row.

    Non-OPUS tuned rows with splitK > 1 reduce through BF16 atomics, whose
    order is not deterministic; OPUS split-K reduces in a fixed order and its
    rows do not depend on M. Zero rows appended to M move the call onto a
    usable row and leave every original row unchanged. ATOM rollout wraps its own
    ``TunedGemm.mm`` with this (``engine/alignment/decode_align.py``), so both
    sides pick the same kernel for a row. ``x`` is ``(M, K)`` or ``(..., K)``.

    With ``ATOMRL_ALIGN_GEMM=rowinv`` BF16 calls run :func:`aligned_bf16.rowinv_mm`
    instead, whose rows do not depend on M under any tile config.
    """
    if (
        aligned_bf16.enabled()
        and aligned_bf16.supports(x, weight, bias)
        and otype in (None, x.dtype)
    ):
        return aligned_bf16.rowinv_mm(x, weight, out=out)
    if out is not None:
        out.copy_(stable_mm(raw_mm, gemm, x, weight, bias, otype))
        return out
    n, k = weight.shape
    m = x.numel() // k
    orig_shape = x.shape
    x_2d = x.reshape(m, k)
    key = (m, n, k, bias is not None, x.dtype)
    stable = _stable_m_cache.get(key)
    if stable is None:
        dtype = str(x.dtype)
        for stable in range(m, m + 512):
            cfg = get_GEMM_A16W16_config(stable, n, k, bias is not None, dtype, dtype)
            split = cfg.get("splitK") if cfg else None
            if split is None or int(split) <= 1 or cfg.get("libtype") == "opus":
                break
        else:
            # Rows of this call may depend on M; ATOMRL_ALIGN_GEMM=rowinv avoids it.
            logger.warning(
                "stable_mm: no OPUS or splitK<=1 tuned row in M=[%d, %d) for "
                "N=%d K=%d %s; running M=%d unpadded, so its rows may not match "
                "the other side bit for bit",
                m,
                m + 512,
                n,
                k,
                dtype,
                m,
            )
            stable = m
        _stable_m_cache[key] = stable
    if stable == m:
        return raw_mm(gemm, x_2d, weight, bias, otype=otype).reshape(
            *orig_shape[:-1], n
        )
    x_2d = torch.cat([x_2d, x_2d.new_zeros(stable - m, k)], dim=0)
    out = raw_mm(gemm, x_2d, weight, bias, otype=otype)
    return out[:m].reshape(*orig_shape[:-1], n).contiguous()


_TGEMM = TunedGemm()
_RAW_MM = TunedGemm.mm


class _LinearFn(torch.autograd.Function):
    """``x @ cat(weights).T`` on ``TunedGemm.mm``; the backward is a dense matmul."""

    @staticmethod
    def forward(ctx, x, *weights):
        weight = weights[0] if len(weights) == 1 else torch.cat(weights, dim=0)
        ctx.save_for_backward(x, *weights)
        return stable_mm(_RAW_MM, _TGEMM, x, weight, None, otype=x.dtype)

    @staticmethod
    def backward(ctx, grad_out):
        x, *weights = ctx.saved_tensors
        weight = weights[0] if len(weights) == 1 else torch.cat(weights, dim=0)
        grad_2d = grad_out.reshape(-1, grad_out.shape[-1])
        grad_x = (grad_2d @ weight).reshape(x.shape)
        grad_w = grad_2d.t() @ x.reshape(-1, x.shape[-1])
        return (grad_x, *grad_w.split([w.shape[0] for w in weights], dim=0))


def _bf16_linear(x, *mods):
    return _LinearFn.apply(x, *(m.weight for m in mods))


def _fp8_linear(x, *mods):
    return fp8_dense(x, mods[0], *(m.weight for m in mods))


class _RMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps):
        ctx.save_for_backward(x, weight)
        ctx.eps = eps
        return rmsnorm2d_fwd(x.reshape(-1, x.shape[-1]), weight, eps).reshape(x.shape)

    @staticmethod
    def backward(ctx, grad_out):
        x, weight = ctx.saved_tensors
        x_2d = x.reshape(-1, x.shape[-1])
        # _rmsnorm_backward takes rsigma; recompute it as the forward did.
        rsigma = torch.rsqrt(x_2d.float().pow(2).mean(dim=-1) + ctx.eps)
        dx, dw = _rmsnorm_backward(
            grad_out.reshape(-1, grad_out.shape[-1]), x_2d, weight, rsigma
        )
        return dx.reshape(x.shape), dw, None


class _AddRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, residual, weight, eps):
        x_2d = x.reshape(-1, x.shape[-1])
        out = torch.empty_like(x_2d)
        residual_out = torch.empty_like(x_2d)
        rmsnorm2d_fwd_with_add(
            out,
            x_2d,
            residual.reshape(-1, residual.shape[-1]),
            residual_out,
            weight,
            float(eps),
            use_model_sensitive_rmsnorm=0,
        )
        ctx.save_for_backward(residual_out, weight)
        ctx.eps = float(eps)
        ctx.shape = x.shape
        return out.view(x.shape), residual_out.view(x.shape)

    @staticmethod
    def backward(ctx, grad_out, grad_residual):
        residual_out, weight = ctx.saved_tensors
        rsigma = torch.rsqrt(residual_out.float().pow(2).mean(dim=-1) + ctx.eps)
        dx, dw = _rmsnorm_backward(
            grad_out.reshape(-1, grad_out.shape[-1]), residual_out, weight, rsigma
        )
        if grad_residual is not None:
            dx = dx + grad_residual.reshape(-1, grad_residual.shape[-1])
        dx = dx.view(ctx.shape)
        # Two inputs, two storages. Autograd may accumulate each gradient in
        # place, and one shared tensor would be added into twice.
        return dx, dx.clone(), dw, None


def _rmsnorm_rows_backward(grad, x, weight, eps, dim):
    """RMSNorm backward over ``dim``-wide rows of ``x`` (rows may be strided)."""
    x_2d = x.reshape(-1, dim)
    rsigma = torch.rsqrt(x_2d.float().pow(2).mean(dim=-1) + eps)
    dx, dw = _rmsnorm_backward(grad.reshape(-1, dim), x_2d, weight, rsigma)
    return dx.reshape(x.shape), dw


class _QKNormFn(torch.autograd.Function):
    """q_norm and k_norm in one :func:`aligned_bf16.qk_rmsnorm` launch, as rollout runs them."""

    @staticmethod
    def forward(ctx, q, k, weight_q, weight_k, eps, head_dim):
        ctx.save_for_backward(q, k, weight_q, weight_k)
        ctx.eps = eps
        ctx.head_dim = head_dim
        return aligned_bf16.qk_rmsnorm(q, k, weight_q, weight_k, eps, head_dim)

    @staticmethod
    def backward(ctx, grad_q, grad_k):
        q, k, weight_q, weight_k = ctx.saved_tensors
        dq, dwq = _rmsnorm_rows_backward(grad_q, q, weight_q, ctx.eps, ctx.head_dim)
        dk, dwk = _rmsnorm_rows_backward(grad_k, k, weight_k, ctx.eps, ctx.head_dim)
        return dq, dk, dwq, dwk, None, None


class AtomRMSNorm(torch.nn.Module):
    """RMSNorm on ``rmsnorm2d_fwd``; with a residual, ``rmsnorm2d_fwd_with_add``."""

    def __init__(self, weight, eps):
        super().__init__()
        self.weight = torch.nn.Parameter(weight.data.clone())
        self.eps = eps

    def forward(self, x, residual=None):
        if residual is None:
            return _RMSNormFn.apply(x, self.weight, self.eps)
        return _AddRMSNormFn.apply(x, residual, self.weight, self.eps)


class _SiluAndMulFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        out = torch.empty(
            (*x.shape[:-1], x.shape[-1] // 2), device=x.device, dtype=x.dtype
        )
        silu_and_mul(out, x)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        (x,) = ctx.saved_tensors
        d = x.shape[-1] // 2
        gate, up = x[..., :d], x[..., d:]
        # The exact derivative of silu(gate) * up in PyTorch ops, in x's dtype. The
        # forward is aiter's fused kernel, so the two need not round alike.
        sig = torch.sigmoid(gate)
        d_gate = grad_out * up * (sig + gate * sig * (1.0 - sig))
        d_up = grad_out * (gate * sig)
        return torch.cat([d_gate, d_up], dim=-1)


# shared rotary -> {(device, dtype): private rotary with that cache}
_ROPE_VARIANTS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_ROPE_LOCK = threading.Lock()


class _CachedRoPE:
    """aiter's rotary with its cos/sin cache built on the activation's device.

    A CPU-built cache first differs at position 64 for Qwen3-8B.

    ``get_rope`` hands every layer, and every engine of the process, the same
    rotary object, so ``on`` never writes to it: a cache on another device or
    in another dtype is a private copy, built once per (device, dtype) under a
    lock and shared by all layers.
    """

    def __init__(self, rotary):
        self.rotary = rotary

    def on(self, q):
        rotary = self.rotary
        if rotary.cos_cache.device == q.device and rotary.cos_cache.dtype == q.dtype:
            return rotary
        key = (q.device, q.dtype)
        with _ROPE_LOCK:
            variants = _ROPE_VARIANTS.setdefault(rotary, {})
            variant = variants.get(key)
            if variant is None:
                variant = variants[key] = self._variant(rotary, q)
        return variant

    @staticmethod
    def _variant(rotary, q):
        if rotary.cos_cache.device != q.device:
            with torch.device(q.device):
                return type(rotary)(
                    rotary.head_size,
                    rotary.rotary_dim,
                    rotary.max_position_embeddings,
                    rotary.base,
                    rotary.is_neox_style,
                    q.dtype,
                )
        variant = copy.deepcopy(rotary)
        variant.cos_cache = rotary.cos_cache.to(dtype=q.dtype)
        variant.sin_cache = rotary.sin_cache.to(dtype=q.dtype)
        return variant


class _RoPEFn(torch.autograd.Function):
    """Rotate q and k in place on copies; the backward applies the conjugate rotation."""

    @staticmethod
    def forward(ctx, q, k, positions, rope):
        rotary = rope.on(q)
        ctx.rotary = rotary
        ctx.save_for_backward(positions)
        return rotary(positions, q.detach().clone(), k.detach().clone())

    @staticmethod
    def backward(ctx, grad_q, grad_k):
        (positions,) = ctx.saved_tensors
        index = positions.reshape(-1)
        # One row of rotary_dim / 2 per position, whether the cache is stored as
        # (positions, 1, 1, rotary_dim / 2) or with fewer singleton dims.
        cos = ctx.rotary.cos_cache.index_select(0, index).reshape(index.shape[0], -1)
        sin = ctx.rotary.sin_cache.index_select(0, index).reshape(index.shape[0], -1)
        grad_q = _apply_rotary_emb(grad_q, cos, -sin, True)
        grad_k = _apply_rotary_emb(grad_k, cos, -sin, True)
        return grad_q, grad_k, None, None


def _attention_forward(module, linear):
    from transformers.models.qwen3.modeling_qwen3 import (
        ALL_ATTENTION_FUNCTIONS,
        eager_attention_forward,
    )

    cfg = module.config
    head_dim = int(module.head_dim)
    rope = _CachedRoPE(
        get_rope(
            head_dim,
            rotary_dim=head_dim,
            max_position=int(cfg.max_position_embeddings),
            base=cfg.rope_parameters["rope_theta"],
            is_neox_style=True,
            dtype=torch.bfloat16,
        )
    )
    sizes = tuple(
        p.weight.shape[0] for p in (module.q_proj, module.k_proj, module.v_proj)
    )
    fused_qk_norm = aligned_bf16.qk_norm_enabled()

    def forward(
        hidden_states,
        position_embeddings=None,
        attention_mask=None,
        past_key_values=None,
        position_ids=None,
        **kwargs,
    ):
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, head_dim)
        q, k, v = linear(
            hidden_states, module.q_proj, module.k_proj, module.v_proj
        ).split(sizes, dim=-1)
        if fused_qk_norm:
            query, key = _QKNormFn.apply(
                q.reshape(-1, sizes[0]),
                k.reshape(-1, sizes[1]),
                module.q_norm.weight,
                module.k_norm.weight,
                float(module.q_norm.eps),
                head_dim,
            )
            query = query.view(hidden_shape)
            key = key.view(hidden_shape)
        else:
            query = module.q_norm(q.view(hidden_shape))
            key = module.k_norm(k.view(hidden_shape))
        value = v.view(hidden_shape)
        if position_ids is None:
            position_ids = torch.arange(query.shape[1], device=query.device).expand(
                query.shape[0], -1
            )
        positions = position_ids.reshape(-1).to(dtype=torch.long)
        query_tok, key_tok = _RoPEFn.apply(
            query.reshape(-1, query.shape[-2], query.shape[-1]),
            key.reshape(-1, key.shape[-2], key.shape[-1]),
            positions,
            rope,
        )
        query_states = query_tok.view_as(query).transpose(1, 2)
        key_states = key_tok.view_as(key).transpose(1, 2)
        value_states = value.transpose(1, 2)
        if past_key_values is not None:
            key_states, value_states = past_key_values.update(
                key_states, value_states, module.layer_idx
            )
        attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
            module.config._attn_implementation, eager_attention_forward
        )
        attn_output, attn_weights = attention_interface(
            module,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not module.training else module.attention_dropout,
            scaling=module.scaling,
            sliding_window=module.sliding_window,
            **kwargs,
        )
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        return linear(attn_output, module.o_proj), attn_weights

    return forward


def _mlp_forward(module, linear):
    def forward(x):
        gate_up = linear(x, module.gate_proj, module.up_proj)
        return linear(_SiluAndMulFn.apply(gate_up), module.down_proj)

    return forward


def _router_forward(gate):
    """Qwen3-MoE router on the gate logits ATOM's gate computes and ATOM's route."""
    from atomrl.engine.alignment.align_moe import bi_router_gemm
    from atomrl.moe.batch_invariant_experts import fused_route, router_gemm
    from atomrl.moe.rollout_routing import replay_installed

    if bi_router_gemm():
        logits_of = router_gemm
    else:
        logits_of = _LinearFn.apply

    def forward(hidden_states):
        if replay_installed():
            raise RuntimeError(
                "ATOMRL_CONSISTENT=1 routes like rollout; disable rollout routing replay"
            )
        x = hidden_states.reshape(-1, gate.hidden_dim)
        logits = logits_of(x, gate.weight)
        weights, ids, _ = fused_route(logits, gate.top_k, bool(gate.norm_topk_prob))
        return logits, weights, ids

    return forward


def _enable_atom_moe(mlp, fp8):
    from atomrl.moe.batch_invariant_experts import BatchInvariantHFExperts
    from atomrl.moe.batch_invariant_fp8_experts import BatchInvariantFp8HFExperts

    experts_cls = BatchInvariantFp8HFExperts if fp8 else BatchInvariantHFExperts
    mlp.experts = experts_cls(mlp.experts)
    mlp.gate.forward = _router_forward(mlp.gate)


def _split_residual(hidden_states):
    """Qwen3 hidden states are rank 3; rank 4 with a leading 2 is (hidden, residual)."""
    if hidden_states.dim() == 4 and hidden_states.shape[0] == 2:
        return hidden_states[0], hidden_states[1]
    return hidden_states, None


def _layer_forward(layer):
    # The residual rides in the layer output, the next layer's positional
    # input, so activation checkpointing saves and replays it with the layer.
    # The output stays one plain tensor, so HF's decoder loop treats it as any
    # hidden state; only these patched layers and the final norm read it, via
    # _split_residual.
    def forward(
        hidden_states,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        use_cache=False,
        position_embeddings=None,
        **kwargs,
    ):
        hidden_states, carried = _split_residual(hidden_states)
        if carried is None:
            residual = hidden_states
            hidden_states = layer.input_layernorm(hidden_states)
        else:
            hidden_states, residual = layer.input_layernorm(hidden_states, carried)
        hidden_states, _ = layer.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states, residual = layer.post_attention_layernorm(
            hidden_states, residual
        )
        hidden_states = layer.mlp(hidden_states)
        return torch.stack((hidden_states, residual), dim=0)

    return forward


def _final_norm_forward(norm):
    def forward(hidden_states):
        hidden_states, residual = _split_residual(hidden_states)
        if residual is None:
            return AtomRMSNorm.forward(norm, hidden_states)
        out, _ = AtomRMSNorm.forward(norm, hidden_states, residual)
        return out

    return forward


def _stacked_residual_stream(output: torch.Tensor) -> torch.Tensor:
    return output[0] + output[1]


def enable_atom_forward(model, *, fp8: bool = False):
    """Install the ATOM-matched forward on an HF Qwen3 or Qwen3-MoE causal LM, in place.

    ``fp8`` runs the block linears and routed experts as ATOM ``per_block_fp8``
    (blockscale bpreshuffle GEMMs, per_1x128 experts); the MoE gate and
    ``lm_head`` stay BF16 either way.
    """
    from atomrl.engine.alignment import qlen1_kernels

    logger.info(
        "alignment constants (trainer): %s", qlen1_kernels.alignment_signature()
    )
    backbone = model.model
    layers = backbone.layers
    if type(layers[0]).__name__ not in ("Qwen3DecoderLayer", "Qwen3MoeDecoderLayer"):
        raise ValueError(
            f"ATOMRL_CONSISTENT=1 supports Qwen3 and Qwen3-MoE, got {type(layers[0]).__name__}"
        )
    linear = _fp8_linear if fp8 else _bf16_linear

    for module in model.modules():
        for name, child in list(module.named_children()):
            if type(child).__name__ in ("Qwen3RMSNorm", "Qwen3MoeRMSNorm"):
                setattr(module, name, AtomRMSNorm(child.weight, child.variance_epsilon))
    moe_blocks = 0
    for layer in layers:
        attn, mlp = layer.self_attn, layer.mlp
        is_moe = hasattr(mlp, "experts")
        projs = [attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj]
        if not is_moe:
            projs += [mlp.gate_proj, mlp.up_proj, mlp.down_proj]
        for proj in projs:
            if proj.bias is not None:
                raise ValueError(
                    "ATOMRL_CONSISTENT=1 needs bias-free Qwen3 projections"
                )
        if attn.config.rope_parameters.get("rope_type", "default") != "default":
            raise ValueError("ATOMRL_CONSISTENT=1 supports default RoPE only")
        attn.forward = _attention_forward(attn, linear)
        if is_moe:
            _enable_atom_moe(mlp, fp8)
            moe_blocks += 1
        else:
            mlp.forward = _mlp_forward(mlp, linear)
        layer.forward = _layer_forward(layer)
        # The layer returns ``torch.stack((hidden, residual))``; the un-normed
        # residual stream a draft taps is their sum (draft_capture reads this).
        layer.aux_hidden_state = _stacked_residual_stream
    backbone.norm.forward = _final_norm_forward(backbone.norm)
    lm_head = model.lm_head
    lm_head.forward = lambda x: _bf16_linear(x, lm_head)
    logger.info(
        "ATOM-matched forward on %d Qwen3 layers, %d MoE (linears=%s, lm_head=bf16)",
        len(layers),
        moe_blocks,
        "fp8 blockscale" if fp8 else "bf16 TunedGemm",
    )
    return model
