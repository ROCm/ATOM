# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Runtime patches for SimWAM NAVSIM FlowGRPO: Lumen kernels and a faster training loop.

SimWAM is not modified; every change here is applied at run time behind a switch.

``enable_lumen`` runs after ``configure_grpo`` so the video expert, the LoRA-wrapped action
expert, the frozen reference expert and the VAE are all in the module tree. Quantization
stays off. ``LUMEN_ENABLE`` lists the ``LumenConfig`` flags to apply:

* ``hf_attn_patch`` -- ``F.scaled_dot_product_attention`` through Lumen attention. A bool
  keep-mask (True = attend) becomes an additive bias; masked calls that need a gradient
  stay on torch.
* ``aiter_conv`` -- ``nn.Conv2d`` and ``nn.Conv3d`` through AITER. ``CausalConv3d.forward``
  is left in place; only ``_conv_forward`` changes.

Each flag is applied on its own, so one kernel failing to load does not turn the others
off. The training-loop patches (``install_*``) are listed in README.md; manual data
parallel and the training CUDA graphs live in ``manual_dp.py`` and ``train_graphs.py``.
"""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

_OFF = {"", "0", "false", "none", "off"}
# counters of the verify modes, by patch
_STATS = {}
# values of the switches read inside other patches (set when those patches are installed)
_RT = {}


def _switch(env: str, default: str) -> bool:
    """Record the switch's value in ``_RT`` and return it."""
    on = os.environ.get(env, default).strip().lower() not in _OFF
    _RT[env] = on
    return on


_PATCHES = ("hf_attn_patch", "aiter_conv")
# applied by this plugin, not by LumenConfig


def _log_coverage(model) -> None:
    from torch import nn

    n_linear = n_conv2d = n_conv3d = 0
    for module in model.modules():
        if isinstance(module, nn.Conv3d):
            n_conv3d += 1
        elif isinstance(module, nn.Conv2d):
            n_conv2d += 1
        elif isinstance(module, nn.Linear):
            n_linear += 1
    parts = []
    for name in ("video_expert", "action_expert", "ref_action_expert", "vae"):
        child = getattr(model, name, None)
        if child is None:
            continue
        nparam = sum(p.numel() for p in child.parameters()) / 1e9
        parts.append(f"{name}={nparam:.2f}B")
    logger.info(
        "SimWAM coverage: %s | nn.Linear=%d nn.Conv2d=%d nn.Conv3d=%d",
        ", ".join(parts) or "unpacked",
        n_linear,
        n_conv2d,
        n_conv3d,
    )


def install_grpo_hook() -> None:
    """Apply Lumen after ``configure_grpo`` without editing SimWAM sources.

    ``configure_grpo`` copies the frozen reference expert and wraps LoRA on
    the action expert. Patching any earlier would miss those modules.
    """
    from simwam.models.wan22.simwam_grpo import ActionGRPOMixin

    if getattr(ActionGRPOMixin.configure_grpo, "_lumen_hook", False):
        return
    original = ActionGRPOMixin.configure_grpo

    def configure_grpo(self, grpo_cfg):
        original(self, grpo_cfg)
        spec = os.environ.get("LUMEN_ENABLE", "").strip()
        if spec:
            enable_lumen(self, spec)

    configure_grpo._lumen_hook = True
    ActionGRPOMixin.configure_grpo = configure_grpo


def install_lora_init_seed() -> None:
    """Seed every RNG right before ``configure_grpo``, i.e. before LoRA A is initialised.

    On the NAVSIM path SimWAM seeds only in the trainer, after ``configure_grpo`` has drawn
    LoRA A with ``kaiming_uniform_``, so two runs of the same config start from different
    adapters. This calls SimWAM's ``set_global_seed`` (which adds the rank) first; the trainer
    re-seeds later exactly as before, so rollout noise is unchanged.
    ``SIMWAM_GRPO_LORA_SEED`` sets the seed (default 42, the config's ``seed``); ``off`` disables.
    """
    value = os.environ.get("SIMWAM_GRPO_LORA_SEED", "42").strip()
    if value.lower() in _OFF:
        return
    from simwam.models.wan22.simwam_grpo import ActionGRPOMixin
    from simwam.utils.pytorch_utils import set_global_seed

    if getattr(ActionGRPOMixin.configure_grpo, "_lora_seed", False):
        return
    seed = int(value)
    original = ActionGRPOMixin.configure_grpo

    def configure_grpo(self, grpo_cfg):
        set_global_seed(seed)
        original(self, grpo_cfg)

    configure_grpo._lora_seed = True
    ActionGRPOMixin.configure_grpo = configure_grpo
    logger.info("RNGs are seeded with %d (+rank) before LoRA initialisation", seed)


def install_ref_logprob_cache() -> None:
    """Score each rollout with the frozen reference expert once, not once per inner epoch.

    ``_policy_loss`` runs ``action_chain_logprobs(..., use_ref=True)`` under ``no_grad`` in
    every inner epoch, on the same rollout (``cond_bg``, chain, timesteps, deltas, stoch_idx)
    and with the frozen ``ref_action_expert``, so all epochs get the same result. The first
    result is kept on the rollout dict and returned to the later epochs.
    ``SIMWAM_GRPO_REF_CACHE=0`` turns this off.
    """
    if os.environ.get("SIMWAM_GRPO_REF_CACHE", "1").strip().lower() in _OFF:
        return
    from simwam.models.wan22.simwam_grpo import ActionGRPOMixin
    from simwam.trainer_grpo import SimWAMGRPOTrainer

    if getattr(SimWAMGRPOTrainer._policy_loss, "_ref_cache", False):
        return
    current = {"rollout": None}
    policy_loss = SimWAMGRPOTrainer._policy_loss
    logprobs = ActionGRPOMixin.action_chain_logprobs

    def _policy_loss(self, model, rollout, *args, **kwargs):
        current["rollout"] = rollout
        try:
            return policy_loss(self, model, rollout, *args, **kwargs)
        finally:
            current["rollout"] = None

    def action_chain_logprobs(self, *args, **kwargs):
        rollout = current["rollout"]
        if not kwargs.get("use_ref") or rollout is None:
            return logprobs(self, *args, **kwargs)
        cached = rollout.get("_ref_logprobs")
        if cached is None:
            cached = logprobs(self, *args, **kwargs)
            rollout["_ref_logprobs"] = cached
        return cached

    _policy_loss._ref_cache = True
    SimWAMGRPOTrainer._policy_loss = _policy_loss
    ActionGRPOMixin.action_chain_logprobs = action_chain_logprobs
    logger.info("Reference log-probs are computed once per rollout")


_LEAN_ATTN = {"on": False, "flag": None}


def install_lean_lumen_attention() -> None:
    """Make ``hf_attn_patch``'s masked no-grad attention capturable, and launch it once per call.

    ``hf_attn_patch`` sends masked no-grad calls to Lumen's Triton ``attn_fwd``, whose
    dispatcher copies unit scales from the host; under CUDA graph capture that copy raises and
    ``hf_attn_patch`` silently falls back to torch SDPA, so a captured graph would record a
    different kernel. Both modes call the same Triton forward with resident scales instead.
    * ``1`` (default): inside ``action_velocity`` the masks (the action rows of the MoT mask and
      the context mask) are all True, so ``hf_attn_patch``'s bias is all zeros. The same zero
      bias is kept resident and broadcast over the batch with stride 0, so one launch serves
      all samples instead of one launch per sample, and the bias is not rebuilt per call.
      Whether the masks are all True is checked once per condition, outside capture; other
      calls go to ``hf_attn_patch`` and are never captured.
    * ``loop``: ``hf_attn_patch``'s path op for op (bias built from the mask, one launch per
      sample when the mask differs per sample) for every masked no-grad call.
    Needs ``hf_attn_patch`` in ``LUMEN_ENABLE``. ``SIMWAM_GRPO_LEAN_ATTN=0`` turns this off;
    ``SIMWAM_GRPO_LEAN_ATTN_VERIFY=1`` also runs ``hf_attn_patch`` on every uncaptured call and
    counts outputs that are not bit-identical.
    """
    mode = os.environ.get("SIMWAM_GRPO_LEAN_ATTN", "1").strip().lower()
    if mode in _OFF:
        return
    import torch
    import torch.nn.functional as F
    from simwam.models.wan22.simwam_grpo import ActionGRPOMixin

    if getattr(ActionGRPOMixin.action_velocity, "_lean_attn", False):
        return

    def attention_triton_forward_impl(*args):
        from atomrl.lumen.kernels.attention.attention_impl import (
            attention_triton_forward_impl as impl,
        )

        return impl(*args)

    verify = os.environ.get("SIMWAM_GRPO_LEAN_ATTN_VERIFY", "0") == "1"
    stats = {"lean": 0, "mismatch": 0, "max_diff": 0.0}
    inner = {"sdpa": None, "ones": {}, "zeros": {}}

    def mask_flag(cond, action_len):
        key = f"_lean_attn_all_true_{action_len}"
        flag = cond.get(key)
        if flag is None:
            vs = int(cond["video_seq_len"])
            flag = bool(
                cond["attention_mask"][vs : vs + action_len, : vs + action_len].all()
            ) and bool(cond["context_mask"].all())
            cond[key] = flag
        return flag

    def triton(q, k, v, bias, one):
        return attention_triton_forward_impl(
            q,
            k,
            v,
            1.0,
            one,
            one,
            one,
            0.0,
            q.shape[-1] ** (-0.5),
            False,
            -1,
            -1,
            bias,
            None,
            False,
            False,
        )[0]

    def replica(query, key, value, attn_mask, q, k, v, one):
        # hf_attn_patch's masked no-grad path, op for op
        b, h, sq, _ = query.shape
        target = (b, h, sq, key.shape[-2])
        bias = torch.zeros(attn_mask.shape, dtype=query.dtype, device=attn_mask.device)
        bias = bias.masked_fill(~attn_mask, torch.finfo(query.dtype).min)
        if tuple(bias.shape) != target:
            while bias.dim() < 4:
                bias = bias.unsqueeze(0)
            bias = bias.expand(target)
        if q.shape[0] > 1 and bias.stride(0) != 0:
            return torch.cat(
                [
                    triton(
                        q[i : i + 1], k[i : i + 1], v[i : i + 1], bias[i : i + 1], one
                    )
                    for i in range(q.shape[0])
                ],
                dim=0,
            )
        return triton(q, k, v, bias, one)

    def sdpa(
        query,
        key,
        value,
        attn_mask=None,
        dropout_p=0.0,
        is_causal=False,
        scale=None,
        **kwargs,
    ):
        if (
            (mode != "loop" and not _LEAN_ATTN["on"])
            or attn_mask is None
            or attn_mask.dtype != torch.bool
            or kwargs
            or dropout_p
            or is_causal
            or scale is not None
            or (
                torch.is_grad_enabled()
                and (query.requires_grad or key.requires_grad or value.requires_grad)
            )
        ):
            return inner["sdpa"](
                query,
                key,
                value,
                attn_mask=attn_mask,
                dropout_p=dropout_p,
                is_causal=is_causal,
                scale=scale,
                **kwargs,
            )
        q = query.transpose(1, 2).contiguous()
        k = key.transpose(1, 2).contiguous()
        v = value.transpose(1, 2).contiguous()
        # Lumen's dispatcher builds its unused unit scales with torch.tensor([1.0], device=...), a host
        # copy that cannot be captured; pass resident ones instead (made on the first, eager, call:
        # the graphs warm up eagerly before capturing)
        one = inner["ones"].get(q.device)
        if one is None:
            one = inner["ones"][q.device] = torch.ones(1, device=q.device)
        if mode == "loop":
            out = replica(query, key, value, attn_mask, q, k, v, one).transpose(1, 2)
            stats["lean"] += 1
            if verify and not torch.cuda.is_current_stream_capturing():
                ref = inner["sdpa"](query, key, value, attn_mask=attn_mask)
                if not torch.equal(ref, out):
                    stats["mismatch"] += 1
                    stats["max_diff"] = max(
                        stats["max_diff"],
                        float((ref.float() - out.float()).abs().max()),
                    )
            return out
        b, h, sq, sk = query.shape[0], query.shape[1], query.shape[2], key.shape[2]
        zkey = (q.device, q.dtype, sq, sk)
        zero = inner["zeros"].get(zkey)
        if zero is None:
            zero = inner["zeros"][zkey] = torch.zeros(
                (1, 1, sq, sk), dtype=q.dtype, device=q.device
            )
        # the same zero bias hf_attn_patch builds, broadcast over batch (stride 0) so one launch serves
        # every sample; the kernel ignores the bias batch stride, which is why hf_attn_patch loops
        out = triton(q, k, v, zero.expand(b, h, sq, sk), one).transpose(1, 2)
        stats["lean"] += 1
        if verify and not torch.cuda.is_current_stream_capturing():
            ref = inner["sdpa"](query, key, value, attn_mask=attn_mask)
            if not torch.equal(ref, out):
                stats["mismatch"] += 1
                stats["max_diff"] = max(
                    stats["max_diff"], float((ref.float() - out.float()).abs().max())
                )
        return out

    original = ActionGRPOMixin.configure_grpo

    def configure_grpo(self, grpo_cfg):
        original(self, grpo_cfg)
        from atomrl.lumen.ops.attention import hf_patch

        if hf_patch._original_sdpa is not None and inner["sdpa"] is None:
            inner["sdpa"] = F.scaled_dot_product_attention
            F.scaled_dot_product_attention = sdpa
            logger.info(
                "hf_attn_patch: all-True masks inside action_velocity take one bias-free Triton launch "
                "(verify=%s)",
                verify,
            )

    velocity = ActionGRPOMixin.action_velocity

    def action_velocity(self, latents_action, timestep_action, cond, use_ref=False):
        if inner["sdpa"] is None:
            return velocity(
                self, latents_action, timestep_action, cond, use_ref=use_ref
            )
        previous = _LEAN_ATTN["on"]
        _LEAN_ATTN["on"] = mask_flag(cond, int(latents_action.shape[1]))
        try:
            return velocity(
                self, latents_action, timestep_action, cond, use_ref=use_ref
            )
        finally:
            _LEAN_ATTN["on"] = previous

    action_velocity._lean_attn = True
    action_velocity.stats = stats
    _STATS["lean_attn"] = stats
    ActionGRPOMixin.configure_grpo = configure_grpo
    ActionGRPOMixin.action_velocity = action_velocity
    if mode == "loop":
        # the replica is capture-safe for any mask
        _LEAN_ATTN["flag"] = lambda cond, action_len: (
            "loop" if inner["sdpa"] is not None else None
        )
    else:
        _LEAN_ATTN["flag"] = lambda cond, action_len: (
            mask_flag(cond, action_len) if inner["sdpa"] is not None else None
        )


_DROP = {"on": False}


def _masks_all_true(cond) -> bool:
    flag = cond.get("_masks_all_true")
    if flag is None:
        vs, al = int(cond["video_seq_len"]), int(cond["action_horizon"])
        flag = bool(cond["attention_mask"][vs : vs + al, : vs + al].all()) and bool(
            cond["context_mask"].all()
        )
        cond["_masks_all_true"] = flag
    return flag


def _prefill_masks_all_true(video_context_payload, video_attention_mask) -> bool:
    ctx = (video_context_payload or {}).get("mask")
    return bool(video_attention_mask.all()) and (ctx is None or bool(ctx.all()))


def install_drop_true_masks() -> None:
    """Call SDPA without the attention masks when they are all True.

    In this example every mask the action expert and the video prefill pass to SDPA is all True:
    the GRPO condition is a single frame (so ``first_frame_causal`` masks nothing), the action rows
    of the MoT mask see every video and action token, and the NAVSIM dataset sets the text mask to
    ones (``context_mask = torch.ones_like(...)`` after zeroing the padding). A bool mask still
    sends SDPA to the masked kernels (``hf_attn_patch``'s Lumen Triton for no-grad calls, aotriton
    with a bias for grad-enabled ones); without it torch takes its flash path for both, so
    rollout and training run the same attention forward. The masks are checked once per
    condition (``build_action_condition`` / ``expand_condition``, outside any CUDA graph) and per
    video prefill; a condition with a False entry keeps the masked path. Not bit-identical to
    the masked kernels. ``SIMWAM_GRPO_DROP_MASKS=0`` turns it off.
    With ``SIMWAM_GRPO_AITER_FMHA_GRAD=1`` the grad-enabled calls without a mask go to AITER's
    Triton ``flash_attn_func`` (forward and backward) instead of torch's flash path; no-grad calls
    stay on torch, whose flash forward is AITER's CK kernel already. ``=all`` sends the no-grad
    calls to the same Triton kernel too, so rollout and training attention match again.
    By default (``SIMWAM_GRPO_AITER_ATTN_BWD``, ``0`` turns it off) the grad-enabled calls keep torch's flash
    forward (the rollout's kernel) and run their backward with aiter's flash-attention backward
    (``SIMWAM_GRPO_AITER_ATTN_BWD_DETERMINISTIC``, default 1, selects its deterministic mode).
    """
    if os.environ.get("SIMWAM_GRPO_DROP_MASKS", "1").strip().lower() in _OFF:
        return
    import torch
    import torch.nn.functional as F
    from simwam.models.wan22.mot import MoT
    from simwam.models.wan22.simwam_grpo import ActionGRPOMixin

    if getattr(ActionGRPOMixin.action_velocity, "_drop_masks", False):
        return
    torch_sdpa = torch._C._nn.scaled_dot_product_attention
    fmha_mode = os.environ.get("SIMWAM_GRPO_AITER_FMHA_GRAD", "0").strip().lower()
    fmha_grad = fmha_mode not in _OFF
    fmha_all = fmha_mode == "all"
    stats = {"dropped": 0, "masked": 0, "aiter_fmha": 0}
    state = {"fa": None}

    def aiter_fmha(query, key, value, args, kwargs):
        # SDPA's positional order after attn_mask: dropout_p, is_causal, scale
        opts = dict(zip(("dropout_p", "is_causal", "scale"), args))
        opts.update(kwargs)
        grad = torch.is_grad_enabled() and (
            query.requires_grad or key.requires_grad or value.requires_grad
        )
        if (
            set(opts) - {"dropout_p", "is_causal", "scale"}
            or opts.get("dropout_p")
            or opts.get("is_causal")
            or not (grad or fmha_all)
        ):
            return None
        if state["fa"] is None:
            from aiter.ops.triton.attention.mha import flash_attn_func

            state["fa"] = flash_attn_func
        scale = opts.get("scale") or query.shape[-1] ** (-0.5)
        stats["aiter_fmha"] += 1
        out = state["fa"](
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            dropout_p=0.0,
            softmax_scale=scale,
            causal=False,
        )
        if isinstance(out, (tuple, list)):
            out = out[0]
        return out.transpose(1, 2)

    _switch("SIMWAM_GRPO_AITER_ATTN_BWD", "1")
    attn_det = (
        os.environ.get("SIMWAM_GRPO_AITER_ATTN_BWD_DETERMINISTIC", "1").strip().lower()
        not in _OFF
    )

    class _FlashAiterBwd(torch.autograd.Function):
        # forward: the op torch's SDPA runs for these calls (its flash path; the rollout's no-grad calls run the
        # same kernel), keeping its log-sum-exp; backward: aiter's flash-attention backward on those tensors
        @staticmethod
        def forward(ctx, q, k, v, scale):
            r = torch.ops.aten._scaled_dot_product_flash_attention(
                q, k, v, 0.0, False, False, scale=scale
            )
            out, lse = r[0], r[1]
            ctx.save_for_backward(q, k, v, out, lse)
            ctx.scale = scale
            return out

        @staticmethod
        def backward(ctx, dout):
            from aiter.ops import mha

            q, k, v, out, lse = ctx.saved_tensors
            t = lambda x: x.transpose(1, 2)  # aiter takes [B, S, H, D]
            dq = torch.empty(t(q).shape, dtype=q.dtype, device=q.device)
            dk = torch.empty(t(k).shape, dtype=k.dtype, device=k.device)
            dv = torch.empty(t(v).shape, dtype=v.dtype, device=v.device)
            mha._flash_attn_backward(
                t(dout),
                t(q),
                t(k),
                t(v),
                t(out),
                lse,
                dq,
                dk,
                dv,
                None,
                0.0,
                ctx.scale,
                False,
                -1,
                -1,
                None,
                None,
                attn_det,
            )
            return t(dq), t(dk), t(dv), None

    def aiter_bwd_sdpa(query, key, value, args, kwargs):
        opts = dict(zip(("dropout_p", "is_causal", "scale"), args))
        opts.update(kwargs)
        if (
            set(opts) - {"dropout_p", "is_causal", "scale"}
            or opts.get("dropout_p")
            or opts.get("is_causal")
            or not torch.is_grad_enabled()
            or not (query.requires_grad or key.requires_grad or value.requires_grad)
        ):
            return None
        stats["aiter_attn_bwd"] = stats.get("aiter_attn_bwd", 0) + 1
        return _FlashAiterBwd.apply(
            query, key, value, opts.get("scale") or query.shape[-1] ** (-0.5)
        )

    def wrap_sdpa(prev):
        def sdpa(query, key, value, attn_mask=None, *args, **kwargs):
            if _DROP["on"] and attn_mask is not None and attn_mask.dtype == torch.bool:
                stats["dropped"] += 1
                if fmha_grad:
                    out = aiter_fmha(query, key, value, args, kwargs)
                    if out is not None:
                        return out
                if _RT["SIMWAM_GRPO_AITER_ATTN_BWD"]:
                    out = aiter_bwd_sdpa(query, key, value, args, kwargs)
                    if out is not None:
                        return out
                return torch_sdpa(query, key, value, None, *args, **kwargs)
            if attn_mask is not None:
                stats["masked"] += 1
            return prev(query, key, value, attn_mask, *args, **kwargs)

        sdpa._drop_masks = True
        return sdpa

    original_cfg = ActionGRPOMixin.configure_grpo

    def configure_grpo(self, grpo_cfg):
        # after hf_attn_patch and the lean attention have replaced SDPA, so this runs first
        original_cfg(self, grpo_cfg)
        if not getattr(F.scaled_dot_product_attention, "_drop_masks", False):
            F.scaled_dot_product_attention = wrap_sdpa(F.scaled_dot_product_attention)
            logger.info(
                "all-True attention masks are dropped (torch SDPA without a mask)"
            )

    build = ActionGRPOMixin.build_action_condition
    expand = ActionGRPOMixin.expand_condition

    def build_action_condition(self, *args, **kwargs):
        cond = build(self, *args, **kwargs)
        _masks_all_true(cond)
        return cond

    def expand_condition(self, cond, *args, **kwargs):
        out = expand(self, cond, *args, **kwargs)
        _masks_all_true(out)
        return out

    velocity = ActionGRPOMixin.action_velocity

    def action_velocity(self, latents_action, timestep_action, cond, use_ref=False):
        flag = cond.get("_masks_all_true")
        if flag is None:
            flag = (
                False
                if torch.cuda.is_current_stream_capturing()
                else _masks_all_true(cond)
            )
        previous = _DROP["on"]
        _DROP["on"] = flag
        try:
            return velocity(
                self, latents_action, timestep_action, cond, use_ref=use_ref
            )
        finally:
            _DROP["on"] = previous

    prefill = MoT.prefill_video_cache

    def prefill_video_cache(
        self,
        video_tokens,
        video_freqs,
        video_t_mod,
        video_context_payload,
        video_attention_mask,
    ):
        previous = _DROP["on"]
        if torch.cuda.is_current_stream_capturing():
            # install_prefill_graph checks the masks before capturing
            _DROP["on"] = bool(_DROP.get("prefill_flag"))
        else:
            _DROP["on"] = _prefill_masks_all_true(
                video_context_payload, video_attention_mask
            )
        try:
            return prefill(
                self,
                video_tokens,
                video_freqs,
                video_t_mod,
                video_context_payload,
                video_attention_mask,
            )
        finally:
            _DROP["on"] = previous

    action_velocity._drop_masks = True
    _STATS["drop_masks"] = stats
    ActionGRPOMixin.configure_grpo = configure_grpo
    ActionGRPOMixin.build_action_condition = build_action_condition
    ActionGRPOMixin.expand_condition = expand_condition
    ActionGRPOMixin.action_velocity = action_velocity
    MoT.prefill_video_cache = prefill_video_cache


def install_expand_view() -> None:
    """Repeat a one-sample condition's video K/V over the group as a broadcast view instead of a copy.

    ``expand_condition`` repeats every layer's cached video K/V ``group_size`` times along the batch
    (``repeat_interleave``): 60 copies of ``[G, 252, 3072]`` per rollout, about 0.7 GB written and held while the
    condition lives. With one sample per condition (the batch per rank here) the same values are an ``expand``
    view of the ``[1, 252, 3072]`` cache. Every reader copies or concatenates them (the CUDA graphs' static
    buffers, the shared repeated buffers, the attention's ``cat`` with the action K/V), so their outputs are the
    same bit for bit; an in-place write into the view would raise instead of changing other rows. The context and
    its mask are still repeated as before (the context enters GEMMs, whose kernel may depend on the strides).
    ``SIMWAM_GRPO_EXPAND_VIEW=0`` turns it off.
    """
    if not _switch("SIMWAM_GRPO_EXPAND_VIEW", "1"):
        return
    from simwam.models.wan22.simwam_grpo import ActionGRPOMixin

    if getattr(ActionGRPOMixin.expand_condition, "_view", False):
        return
    original = ActionGRPOMixin.expand_condition
    stats = {"views": 0, "copies": 0}

    def expand_condition(self, cond, group_size, *args, **kwargs):
        g = int(group_size)
        kv = cond.get("video_kv_cache") or []
        if (
            g <= 1
            or not kv
            or any(
                t.shape[0] != 1 or t.requires_grad
                for layer in kv
                for t in (layer["k"], layer["v"])
            )
        ):
            stats["copies"] += 1
            return original(self, cond, group_size, *args, **kwargs)
        out = original(
            self, {**cond, "video_kv_cache": []}, group_size, *args, **kwargs
        )
        out["video_kv_cache"] = [
            {
                "k": layer["k"].expand(g, *layer["k"].shape[1:]),
                "v": layer["v"].expand(g, *layer["v"].shape[1:]),
            }
            for layer in kv
        ]
        stats["views"] += 1
        return out

    expand_condition._view = True
    ActionGRPOMixin.expand_condition = expand_condition
    _STATS["expand_view"] = stats
    logger.info("one-sample conditions repeat their video K/V as broadcast views")


def install_action_velocity_graphs() -> None:
    """Replay ``action_velocity`` from CUDA graphs when no gradient is needed.

    The action expert runs on 8 action tokens per sample, so its forward is a few
    thousand small kernels and is bound by launch overhead. Rollout denoising, the
    rollout's old log-probs and the reference log-probs all call ``action_velocity``
    under ``no_grad`` with fixed shapes. One graph is captured per (expert, shapes);
    a call copies its inputs into the graph's static tensors and replays. The KV cache
    of a condition is copied once per condition, not once per call. Inside the graphs the per-layer
    ``cat`` of the cached video K/V and the action K/V writes only the action rows behind the video rows
    of a static buffer (bit-identical; ``SIMWAM_GRPO_KV_SLOT=0`` captures the plain ``cat``; the deterministic
    eval always does).
    ``SIMWAM_GRPO_CUDA_GRAPH=0`` turns this off; ``SIMWAM_GRPO_CUDA_GRAPH_VERIFY=1``
    also runs eager on every call and counts outputs that are not bit-identical.
    """
    if os.environ.get("SIMWAM_GRPO_CUDA_GRAPH", "1").strip().lower() in _OFF:
        return
    import torch
    from simwam.models.wan22.simwam_grpo import ActionGRPOMixin

    if getattr(ActionGRPOMixin.action_velocity, "_cuda_graph", False):
        return
    eager = ActionGRPOMixin.action_velocity
    verify = os.environ.get("SIMWAM_GRPO_CUDA_GRAPH_VERIFY", "0") == "1"
    kv_slot = _switch("SIMWAM_GRPO_KV_SLOT", "1")
    # SIMWAM_GRPO_KV_SLOT_SHARED_NOGRAD=1: the batched no-grad calls (the rollout's log-probs) also write only the
    # action rows, into the static buffers the shared video K/V are the leading rows of (SIMWAM_GRPO_KV_SLOT_TRAIN);
    # while a training forward awaits its backward they use graphs captured without it
    kv_slot_shared = _switch("SIMWAM_GRPO_KV_SLOT_SHARED_NOGRAD", "1")
    # SIMWAM_GRPO_KV_SLOT_STEP_SHARED (on; 0 turns it off): the per-step calls (rollout denoising) read the video
    # K/V in place from the leading rows of the condition's shared buffers, filled when the condition is first used,
    # instead of copying them into the graph's own slot buffers on every new condition
    kv_step_shared = _switch("SIMWAM_GRPO_KV_SLOT_STEP_SHARED", "1")
    graphs = {}
    stats = {
        "replay": 0,
        "eager": 0,
        "mismatch": 0,
        "loads": 0,
        "kv_slots": 0,
        "kv_slot_cats": 0,
        "kv_slot_shared_cats": 0,
        "step_shared": 0,
    }
    serial = [0]
    in_eval = [False]
    shared_slot = [False]
    slots = {}
    xshared = {}
    torch_cat = torch.cat

    def slot_cat(tensors, dim=0, *, out=None):
        # [cached video K/V, action K/V] along the sequence: write the action rows behind the video rows
        # of the static buffer the cache is a view of and hand out the buffer, the same values and layout
        # as the concatenation
        if out is None and dim == 1 and len(tensors) == 2:
            a, b = tensors
            hit = slots.get(a.data_ptr())
            shared = False
            if hit is None and shared_slot[0]:
                hit = _KV_TRAIN_SLOTS.get(a.data_ptr())
                shared = hit is not None
                if shared and a.stride() != hit[0].stride():
                    hit = None
            if hit is not None:
                full, sv = hit
                if shared and 0 < a.shape[0] < full.shape[0]:
                    # the leading rows of a shared buffer (SIMWAM_GRPO_KV_SLOT_STEP_SHARED): contiguous, the same
                    # layout as a per-step graph's own slot buffer
                    full = full[: a.shape[0]]
                if (
                    a.dtype == b.dtype == full.dtype
                    and tuple(a.shape) == (full.shape[0], sv, *full.shape[2:])
                    and tuple(b.shape)
                    == (full.shape[0], full.shape[1] - sv, *full.shape[2:])
                ):
                    full[:, sv:].copy_(b)
                    stats["kv_slot_shared_cats" if shared else "kv_slot_cats"] += 1
                    return full
        return (
            torch_cat(tensors, dim) if out is None else torch_cat(tensors, dim, out=out)
        )

    def slot_tensors(cond, tensors, s_tensors):
        # the static video K/V become the leading rows of [B, Sv + Sa, D] buffers, so the graph's per-layer
        # concatenation copies only the action rows instead of the whole cache
        sv = int(cond["video_seq_len"])
        sa = int(cond["attention_mask"].shape[0]) - sv
        for i in range(2 * len(cond["video_kv_cache"])):
            t = tensors[i]
            if t.dim() != 3 or t.shape[1] != sv or sa <= 0 or _kv_shared(t):
                continue
            full = torch.empty(
                (t.shape[0], sv + sa, t.shape[2]), dtype=t.dtype, device=t.device
            )
            view = full[:, :sv]
            view.copy_(t)
            s_tensors[i] = view
            slots[view.data_ptr()] = (full, sv)
            stats["kv_slots"] += 1

    def cond_tensors(cond):
        kv = [t for layer in cond["video_kv_cache"] for t in (layer["k"], layer["v"])]
        return kv + [cond["context"], cond["context_mask"], cond["attention_mask"]]

    def static_cond(cond, tensors):
        n = len(cond["video_kv_cache"])
        kv = [{"k": tensors[2 * i], "v": tensors[2 * i + 1]} for i in range(n)]
        out = dict(cond)
        out.update(
            video_kv_cache=kv,
            context=tensors[-3],
            context_mask=tensors[-2],
            attention_mask=tensors[-1],
        )
        return out

    def capture(
        self,
        latents,
        timestep,
        cond,
        use_ref,
        tensors,
        xkv=None,
        slot=False,
        slot_shared=False,
    ):
        # ActionDiT keeps its RoPE table as a plain CPU attribute and copies it to the
        # device on every forward; a pageable host copy cannot be captured.
        for expert in (self.action_expert, getattr(self, "ref_action_expert", None)):
            freqs = getattr(expert, "freqs", None)
            if torch.is_tensor(freqs) and freqs.device != latents.device:
                expert.freqs = freqs.to(latents.device)
        # Keep the caller's strides: rollout log-probs pass ``chain[:, k]`` slices, and a
        # contiguous copy takes a different GEMM path that differs in the last bf16 bit.
        s_lat = torch.empty_strided(
            latents.shape, latents.stride(), dtype=latents.dtype, device=latents.device
        )
        s_lat.copy_(latents)
        s_t = timestep.clone()
        s_tensors = [t if _kv_shared(t) else t.clone() for t in tensors]
        if slot:
            slot_tensors(cond, tensors, s_tensors)
        s_cond = static_cond(cond, s_tensors)
        if slot or slot_shared:
            torch.cat = slot_cat
            shared_slot[0] = slot_shared
        if xkv is not None:
            # the graph reads the per-layer context K/V from the shared buffers, refilled outside it
            expert = self.ref_action_expert if use_ref else self.action_expert
            _XKV["pre"] = {
                id(b.cross_attn): (xkv[2 * i], xkv[2 * i + 1])
                for i, b in enumerate(expert.blocks)
            }
        try:
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(2):
                    eager(self, s_lat, s_t, s_cond, use_ref=use_ref)
            torch.cuda.current_stream().wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with (
                torch.cuda.graph(graph),
                _capture_oplog("action_ref" if use_ref else "action"),
            ):
                out = eager(self, s_lat, s_t, s_cond, use_ref=use_ref)
        finally:
            torch.cat = torch_cat
            shared_slot[0] = False
            slots.clear()
            _XKV["pre"] = {}
        return {
            "graph": graph,
            "lat": s_lat,
            "t": s_t,
            "tensors": s_tensors,
            "out": out,
            "loaded": None,
        }

    def action_velocity(self, latents_action, timestep_action, cond, use_ref=False):
        if torch.is_grad_enabled() or not latents_action.is_cuda:
            stats["eager"] += 1
            return eager(self, latents_action, timestep_action, cond, use_ref=use_ref)
        tensors = cond_tensors(cond)
        # per-step calls (denoising) read the context K/V computed once per condition; batched calls
        # deduplicate them inside the graph (install_cross_attn_kv)
        xkv = (
            _xattn_precompute(self, cond, use_ref, xshared)
            if _RT.get("SIMWAM_GRPO_XATTN_KV")
            and _XKV["reps"] <= 1
            and not _XKV.get("no_pre")
            else None
        )
        # the lean attention path bakes "masks are all True" into the graph
        lean = (
            _LEAN_ATTN["flag"](cond, int(latents_action.shape[1]))
            if _LEAN_ATTN["flag"]
            else None
        )
        slot = kv_slot and not in_eval[0]
        slot_shared = (
            kv_slot_shared
            and slot
            and _XKV["reps"] > 1
            and bool(_KV_TRAIN_SLOTS)
            and _TRAIN_PENDING["n"] == 0
        )
        step_shared = False
        w = int(getattr(self, "grpo_num_sde_steps", 0) or 0)
        if (
            kv_step_shared
            and slot
            and _XKV["reps"] <= 1
            and _SHARED_KV["repeat"] is not None
            and w > 1
            and not getattr(self, "grpo_merge_sde_window", False)
            and _RT.get("SIMWAM_GRPO_KV_SLOT_TRAIN")
            and _TRAIN_PENDING["n"] == 0
        ):
            shared_tensors = _step_shared_tensors(
                cond, tensors, lambda: _SHARED_KV["repeat"](cond, w)
            )
            if shared_tensors is not None:
                tensors, step_shared = shared_tensors, True
                slot_shared = True
                stats["step_shared"] += 1
        key = (
            bool(use_ref),
            tuple(latents_action.shape),
            tuple(latents_action.stride()),
            tuple(timestep_action.shape),
            int(cond["video_seq_len"]),
            tuple((tuple(t.shape), t.dtype) for t in tensors),
            lean,
            xkv is not None,
            _XKV["reps"],
            slot,
            slot_shared,
            step_shared,
        )
        g = graphs.get(key)
        if g is None and lean is False:
            # hf_attn_patch falls back to torch SDPA when a host copy fails under capture, so a
            # masked call outside the lean path would be recorded with a different kernel
            g = graphs[key] = False
        if g is None:
            try:
                g = capture(
                    self,
                    latents_action,
                    timestep_action,
                    cond,
                    use_ref,
                    tensors,
                    xkv,
                    slot,
                    slot_shared,
                )
            except Exception as exc:  # noqa: BLE001 - any capture failure keeps eager
                logger.warning(
                    "CUDA graph capture of action_velocity failed (%s); using eager",
                    exc,
                )
                g = False
            graphs[key] = g
        if g is False:
            stats["eager"] += 1
            return eager(self, latents_action, timestep_action, cond, use_ref=use_ref)
        tag = cond.get("_cuda_graph_tag")
        if tag is None:
            serial[0] += 1
            tag = cond["_cuda_graph_tag"] = serial[0]
        if g["loaded"] != tag:
            stats["load_mb"] = round(
                stats.get("load_mb", 0.0)
                + _copy_changed(g["tensors"], tensors) / 2**20,
                1,
            )
            g["loaded"] = tag
            stats["loads"] += 1
        g["lat"].copy_(latents_action)
        g["t"].copy_(timestep_action)
        g["graph"].replay()
        out = g["out"].clone()
        stats["replay"] += 1
        if verify:
            ref = eager(self, latents_action, timestep_action, cond, use_ref=use_ref)
            ref2 = eager(self, latents_action, timestep_action, cond, use_ref=use_ref)
            name = f"{'ref' if use_ref else 'policy'}_b{latents_action.shape[0]}"
            by = stats.setdefault("by", {}).setdefault(name, [0, 0, 0.0, 0])
            by[0] += 1
            if not torch.equal(ref, out):
                stats["mismatch"] += 1
                by[1] += 1
                by[2] = max(by[2], float((ref.float() - out.float()).abs().max()))
            if not torch.equal(ref, ref2):
                by[3] += 1
        return out

    action_velocity._cuda_graph = True
    action_velocity.stats = stats
    _STATS["cuda_graph"] = stats
    action_velocity.eager = eager
    ActionGRPOMixin.action_velocity = action_velocity

    if kv_slot:
        from simwam.trainer_grpo import SimWAMGRPOTrainer

        eval_original = SimWAMGRPOTrainer._eval_deterministic

        def eval_deterministic(self):
            # the eval's condition is group_size times the rollout's: its graphs keep the plain cat instead of
            # allocating slot buffers that size next to the static copies
            in_eval[0] = True
            try:
                return eval_original(self)
            finally:
                in_eval[0] = False

        SimWAMGRPOTrainer._eval_deterministic = eval_deterministic
    logger.info("action_velocity replays CUDA graphs under no_grad (verify=%s)", verify)


def install_background_visualize() -> None:
    """Rank 0 renders the periodic rollout figures in a background thread.

    ``_maybe_visualize`` loads the scenes and draws the figures on rank 0 only (about 0.65 s every
    ``vis.every`` steps on NAVSIM), and the other ranks wait for it at the next rollout's reward gather. The
    rollout's tensors the figures need are copied to the host first and the step number is frozen, so the
    figures are the same; the thread draws while training goes on. A rollout without the precomputed
    reference trajectory (which needs the model) is drawn in place as before; a new figure waits for the
    previous one. ``SIMWAM_GRPO_VIS_BACKGROUND=0`` turns it off.
    """
    if not _switch("SIMWAM_GRPO_VIS_BACKGROUND", "1"):
        return
    import atexit
    import threading

    import torch
    from simwam.trainer_grpo import SimWAMGRPOTrainer

    if getattr(SimWAMGRPOTrainer._maybe_visualize, "_background", False):
        return
    original = SimWAMGRPOTrainer._maybe_visualize
    render = SimWAMGRPOTrainer._visualize_rollout
    state = {"thread": None}

    class _AtStep:
        # the trainer as of the visualised step: global_step is frozen, everything else is the trainer's
        def __init__(self, trainer, step):
            self.__dict__.update(_trainer=trainer, global_step=step)

        def __getattr__(self, name):
            return getattr(self._trainer, name)

    def draw(view, rollout):
        try:
            render(view, None, rollout)
        # as in _maybe_visualize: figures never stop training
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "GRPO rollout visualization failed at step %d: %s",
                view.global_step,
                exc,
            )

    def host(t):
        return t.detach().to("cpu", copy=True) if torch.is_tensor(t) else t

    def maybe_visualize(self, model, rollout):
        if not self.vis_enabled or not self.accelerator.is_main_process:
            return
        if self.vis_every <= 0 or self.global_step % self.vis_every != 0:
            return
        if rollout.get("il_abs") is None:
            return original(self, model, rollout)
        if state["thread"] is not None:
            state["thread"].join()
        snapshot = {
            "cond_b": {"action_horizon": int(rollout["cond_b"]["action_horizon"])},
            "tokens": list(rollout["tokens"]),
            "abs_group": host(rollout["abs_group"]),
            "il_abs": host(rollout["il_abs"]),
            "rewards": host(rollout["rewards"]),
        }
        thread = threading.Thread(
            target=draw,
            args=(_AtStep(self, int(self.global_step)), snapshot),
            name="grpo-visualize",
            daemon=True,
        )
        state["thread"] = thread
        thread.start()

    def finish():
        if state["thread"] is not None:
            state["thread"].join(timeout=120)

    atexit.register(finish)
    maybe_visualize._background = True
    SimWAMGRPOTrainer._maybe_visualize = maybe_visualize
    logger.info("rank 0 draws the rollout figures in a background thread")


def install_numa_affinity() -> None:
    """Pin each rank's threads to the CPUs of its GPU's NUMA node.

    torchrun leaves every rank free to run on any CPU of both sockets, so a rank's host work
    (eager condition building, launches) can land on the socket away from its GPU and run a
    little slower than the others', which then wait for it in the gradient all-reduce. After
    ``configure_grpo`` (the device is set by then) the NUMA node of the current GPU is read from
    sysfs and every thread of the process is restricted to that node's CPUs, intersected with
    the CPUs it is already allowed. Processes started later (PDM pool, data loader workers)
    inherit it. Nothing changes when sysfs gives no node. ``SIMWAM_GRPO_NUMA_AFFINITY=1`` turns
    it on.
    """
    if not _switch("SIMWAM_GRPO_NUMA_AFFINITY", "0"):
        return
    import glob

    from simwam.models.wan22.simwam_grpo import ActionGRPOMixin

    if getattr(ActionGRPOMixin.configure_grpo, "_numa", False):
        return
    original = ActionGRPOMixin.configure_grpo
    state = {"node": None, "cpus": None, "orig": None}

    def parse_cpulist(text):
        cpus = set()
        for part in text.strip().split(","):
            if "-" in part:
                a, b = part.split("-")
                cpus.update(range(int(a), int(b) + 1))
            elif part:
                cpus.add(int(part))
        return cpus

    def find_node():
        # No CUDA call here: before the trainer sets the device, querying it would open a HIP context on GPU 0
        # in every rank (and break the NCCL IPC setup). The GPUs this process sees are its /dev/dri render
        # nodes; with HIP_VISIBLE_DEVICES unset or 0..n-1 the LOCAL_RANK-th of them in PCI order is its device.
        pcis = sorted(
            (
                os.path.realpath(f"/sys/class/drm/{os.path.basename(d)}/device")
                for d in glob.glob("/dev/dri/renderD*")
            ),
            key=os.path.basename,
        )
        visible = os.environ.get("HIP_VISIBLE_DEVICES") or os.environ.get(
            "CUDA_VISIBLE_DEVICES"
        )
        rank = int(os.environ.get("LOCAL_RANK", "0"))
        if (
            visible
            and [x.strip() for x in visible.split(",")]
            != [str(i) for i in range(len(pcis))]
        ) or rank >= len(pcis):
            return
        with open(os.path.join(pcis[rank], "numa_node")) as f:
            node = int(f.read().strip())
        if node < 0:
            return
        state["orig"] = os.sched_getaffinity(0)
        with open(f"/sys/devices/system/node/node{node}/cpulist") as f:
            cpus = parse_cpulist(f.read()) & state["orig"]
        if cpus:
            state["node"], state["cpus"] = node, cpus

    def apply():
        if state["cpus"] is None:
            return
        cpus = state["cpus"] if _RT["SIMWAM_GRPO_NUMA_AFFINITY"] else state["orig"]
        for tid in os.listdir("/proc/self/task"):
            try:
                os.sched_setaffinity(int(tid), cpus)
            except OSError:
                pass

    def configure_grpo(self, grpo_cfg):
        original(self, grpo_cfg)
        try:
            find_node()
            apply()
        except Exception as exc:  # noqa: BLE001 - affinity is best effort
            logger.warning("NUMA affinity not set (%s)", exc)
        if state["cpus"] is not None and _RT["SIMWAM_GRPO_NUMA_AFFINITY"]:
            logger.info(
                "rank threads pinned to NUMA node %d (%d CPUs)",
                state["node"],
                len(state["cpus"]),
            )

    configure_grpo._numa = True
    ActionGRPOMixin.configure_grpo = configure_grpo


def install_prefill_graph() -> None:
    """Replay the video prefill of ``build_action_condition`` from a CUDA graph.

    The video expert is frozen and its prefill runs once per rollout condition with fixed
    shapes (one frame, the same context length): about 30 layers of eager ops whose launch cost
    the GPU does not hide, so the host spends far longer on it than the GPU does. One graph is
    captured per input signature (shapes, strides, dtypes, and whether the masks are all True);
    a call copies its inputs into the graph's static tensors, replays, and returns a copy of the
    per-layer K/V. Grad-enabled calls, inputs not all on the GPU and failed captures run eagerly.
    ``SIMWAM_GRPO_PREFILL_GRAPH=0`` turns it off. ``SIMWAM_GRPO_PREFILL_NOCOPY=1`` returns the graph's own
    output tensors (aliases) instead of a copy; a call whose previous outputs are still referenced (the
    storages' use counts are above the graph's own) runs eagerly instead of overwriting them.
    """
    if not _switch("SIMWAM_GRPO_PREFILL_GRAPH", "1"):
        return
    import torch
    from simwam.models.wan22.mot import MoT
    from torch.utils._pytree import tree_flatten, tree_map, tree_unflatten

    if getattr(MoT.prefill_video_cache, "_graph", False):
        return
    eager = MoT.prefill_video_cache
    graphs = {}
    stats = {"replay": 0, "eager": 0, "captured": 0, "nocopy": 0, "busy_eager": 0}
    use_count = getattr(torch._C, "_storage_Use_Count", None)
    nocopy = _switch("SIMWAM_GRPO_PREFILL_NOCOPY", "0") and use_count is not None

    def out_storages(out):
        return [
            t.untyped_storage()._cdata
            for t in tree_flatten(out)[0]
            if torch.is_tensor(t)
        ]

    def capture(self, leaves, spec, flag):
        static, static_leaves = [], []
        for x in leaves:
            if torch.is_tensor(x):
                # an expanded input (the context mask) has stride-0 dims; a static copy with those strides would
                # alias its elements, so it gets dense storage (its values are copied in on every replay)
                if any(st == 0 and n > 1 for st, n in zip(x.stride(), x.shape)):
                    s = torch.empty(x.shape, dtype=x.dtype, device=x.device)
                else:
                    s = torch.empty_strided(
                        x.shape, x.stride(), dtype=x.dtype, device=x.device
                    )
                s.copy_(x)
                static.append(s)
                x = s
            static_leaves.append(x)
        args = tree_unflatten(static_leaves, spec)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                eager(self, *args)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        _DROP["prefill_flag"] = flag
        with torch.cuda.graph(graph), _capture_oplog("prefill"):
            out = eager(self, *args)
        g = {"graph": graph, "static": static, "out": out}
        if nocopy:
            g["storages"] = out_storages(out)
            g["base"] = [use_count(c) for c in g["storages"]]
        return g

    def prefill_video_cache(
        self,
        video_tokens,
        video_freqs,
        video_t_mod,
        video_context_payload,
        video_attention_mask,
    ):
        args = (
            video_tokens,
            video_freqs,
            video_t_mod,
            video_context_payload,
            video_attention_mask,
        )
        leaves, spec = tree_flatten(args)
        tensors = [x for x in leaves if torch.is_tensor(x)]
        if (
            not _RT["SIMWAM_GRPO_PREFILL_GRAPH"]
            or torch.is_grad_enabled()
            or torch.cuda.is_current_stream_capturing()
            or not tensors
            or not all(t.is_cuda for t in tensors)
        ):
            stats["eager"] += 1
            return eager(self, *args)
        flag = _prefill_masks_all_true(video_context_payload, video_attention_mask)
        key = (
            id(self),
            str(spec),
            flag,
            tuple(
                (
                    (tuple(x.shape), tuple(x.stride()), x.dtype)
                    if torch.is_tensor(x)
                    else repr(x)
                )
                for x in leaves
            ),
        )
        g = graphs.get(key)
        if g is None:
            try:
                g = capture(self, leaves, spec, flag)
                stats["captured"] += 1
            except Exception as exc:  # noqa: BLE001 - any capture failure keeps eager
                logger.warning(
                    "CUDA graph capture of the video prefill failed (%s); using eager",
                    exc,
                )
                g = False
            graphs[key] = g
        if g is False:
            stats["eager"] += 1
            return eager(self, *args)
        if nocopy and any(use_count(c) > b for c, b in zip(g["storages"], g["base"])):
            stats["busy_eager"] += 1
            return eager(self, *args)
        for s, t in zip(g["static"], tensors):
            s.copy_(t)
        g["graph"].replay()
        stats["replay"] += 1
        if nocopy:
            stats["nocopy"] += 1
            return tree_map(lambda t: t.detach() if torch.is_tensor(t) else t, g["out"])
        return tree_map(lambda t: t.clone() if torch.is_tensor(t) else t, g["out"])

    prefill_video_cache._graph = True
    _STATS["prefill_graph"] = stats
    MoT.prefill_video_cache = prefill_video_cache
    logger.info("the video prefill replays a CUDA graph")


def install_eval_empty_cache() -> None:
    """Return the allocator's cached blocks to the device after each deterministic eval.

    The eval runs its own shapes on top of the training's resident memory and is the peak; its cached
    blocks would otherwise stay reserved for the rest of the run. ``SIMWAM_GRPO_EVAL_EMPTY_CACHE=0`` turns
    it off.
    """
    if not _switch("SIMWAM_GRPO_EVAL_EMPTY_CACHE", "1"):
        return
    import torch
    from simwam.trainer_grpo import SimWAMGRPOTrainer

    if getattr(SimWAMGRPOTrainer._eval_deterministic, "_empty_cache", False):
        return
    original = SimWAMGRPOTrainer._eval_deterministic

    def eval_deterministic(self):
        try:
            return original(self)
        finally:
            torch.cuda.empty_cache()

    eval_deterministic._empty_cache = True
    SimWAMGRPOTrainer._eval_deterministic = eval_deterministic
    logger.info("the allocator cache is emptied after each deterministic eval")


_CHUNK = {"sizes": None, "views": None, "ops": frozenset()}
# data pointers of the repeated-condition buffers that SIMWAM_GRPO_SHARED_KV shares between the batched
# log-prob calls; the CUDA graphs use them as their static inputs instead of keeping copies
_KV_SHARE = {"ptrs": set()}
# shared video K/V buffer address -> (static [B, Sv + Sa, D] buffer it is the leading rows of, Sv); filled by
# install_batched_logprobs with SIMWAM_GRPO_KV_SLOT_TRAIN, read by the training graphs' capture
_KV_TRAIN_SLOTS = {}
# training-graph forwards whose backward has not run yet: their action rows in _KV_TRAIN_SLOTS are still needed,
# so a no-grad call meanwhile must not write there (SIMWAM_GRPO_KV_SLOT_SHARED_NOGRAD)
_TRAIN_PENDING = {"n": 0}
# install_batched_logprobs' shared_repeat(cond, w): the condition repeated w times in the shared buffers (filled
# when another condition held them), for the per-step graphs with SIMWAM_GRPO_KV_SLOT_STEP_SHARED
_SHARED_KV = {"repeat": None}


def _step_shared_tensors(cond, tensors, get_rep):
    """SIMWAM_GRPO_KV_SLOT_STEP_SHARED: ``tensors`` (the video K/V of every layer, then the other condition
    tensors) with the video K/V replaced by the leading rows of the condition's shared buffers, which are the
    leading rows of the static slot buffers of KV_SLOT_TRAIN; None when they cannot be used (one-sample
    conditions, buffers without slots, other shapes). ``get_rep()`` returns the repeated condition.
    """
    n = 2 * len(cond["video_kv_cache"])
    rows = int(tensors[0].shape[0]) if n else 0
    if rows < 2:
        return None
    rep = get_rep()
    kv = [t for layer in rep["video_kv_cache"] for t in (layer["k"], layer["v"])]
    if len(kv) != n:
        return None
    out = []
    for t, s in zip(tensors[:n], kv):
        if not (
            _kv_shared(s)
            and s.data_ptr() in _KV_TRAIN_SLOTS
            and s.dtype == t.dtype
            and s.dim() == t.dim()
            and s.shape[0] > rows
            and s.shape[1:] == t.shape[1:]
        ):
            return None
        out.append(s[:rows])
    return out + list(tensors[n:])


# SIMWAM_GRPO_TRAIN_GRAD_FLAT: the manual-DP optimizer's flat bf16 gradient buffer and id(param) -> (offset,
# numel, shape) inside it; the training graphs' backward writes the LoRA gradients there
_GRAD_FLAT = {}


_OPLOG = {"sink": {}}
_OPLOG_OPS = frozenset(
    {
        "copy_",
        "clone",
        "cat",
        "_to_copy",
        "contiguous",
        "index_put_",
        "fill_",
        "zero_",
        "add",
        "add_",
        "mul",
        "addcmul",
        "slice_scatter",
        "expand_copy",
        "_unsafe_view",
    }
)
_OPLOG_FILES = ("SimWAM_NAVSIM", "simwam", "lumen")


def _capture_oplog(kind):
    """With SIMWAM_GRPO_CAPTURE_OPLOG=1, record the copy-like aten ops run while a CUDA graph is captured (every
    replay runs them again): output shape, count, bytes and the innermost frames from this example, SimWAM or
    Lumen. Summarised in _STATS["capture_oplog"], the 25 largest by bytes per graph kind. A no-op context
    otherwise."""
    import contextlib

    if os.environ.get("SIMWAM_GRPO_CAPTURE_OPLOG", "0").strip().lower() in _OFF:
        return contextlib.nullcontext()
    import traceback

    import torch
    from torch.utils._python_dispatch import TorchDispatchMode

    sink = _OPLOG["sink"]

    class _OpLog(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            name = func.overloadpacket.__name__
            if name in _OPLOG_OPS and torch.is_tensor(out):
                frames = [
                    f"{os.path.basename(f.filename)}:{f.lineno}"
                    for f in traceback.extract_stack()[:-1]
                    if any(k in f.filename for k in _OPLOG_FILES)
                ]
                key = (kind, name, tuple(out.shape), tuple(frames[-3:]))
                entry = sink.setdefault(key, [0, 0])
                entry[0] += 1
                entry[1] += out.numel() * out.element_size()
            return out

        def __exit__(self, *exc):
            # string keys and values: the timing hook's pstats keeps only scalar entries of each _STATS dict
            rows = sorted(sink.items(), key=lambda kv: (kv[0][0], -kv[1][1]))
            top, seen = {}, {}
            for k, v in rows:
                seen[k[0]] = seen.get(k[0], 0) + 1
                if seen[k[0]] <= 25:
                    top[f"{k[0]} {k[1]} {list(k[2])} {' < '.join(k[3])}"] = (
                        f"n={v[0]} MB={v[1] / 2**20:.2f}"
                    )
            _STATS["capture_oplog"] = top
            return super().__exit__(*exc)

    return _OpLog()


def _fanout_function():
    import torch

    class _Fanout(torch.autograd.Function):
        # ``reps`` aliases of one tensor; the backward adds their gradients in order (g0 + g1) + g2 ..., as the
        # backward of torch.cat([t] * reps) feeds them to ``t``
        @staticmethod
        def forward(ctx, t, reps):
            return tuple(t.view_as(t) for _ in range(reps))

        @staticmethod
        def backward(ctx, *grads):
            total = None
            for g in grads:
                if g is not None:
                    total = g if total is None else total + g
            return total, None

    return _Fanout


def _slot_cat_function():
    import torch

    class _SlotCat(torch.autograd.Function):
        # torch.cat([cached video K/V, action K/V], dim=1) for a cache that is the leading rows of ``full``:
        # writes the action rows behind it and hands out ``full``, the same values and layout as the cat;
        # the backward is the cat's for the action part (the cache needs no gradient)
        @staticmethod
        def forward(ctx, b, full, sv):
            full[:, sv:].copy_(b)
            ctx.sv = sv
            return full.as_strided(full.shape, full.stride())

        @staticmethod
        def backward(ctx, grad):
            return grad.narrow(1, ctx.sv, grad.shape[1] - ctx.sv), None, None

    return _SlotCat


# SIMWAM_GRPO_XATTN_KV: "reps" is the number of steps a batched log-prob call stacks (its context is that many
# copies of the condition's), "pre" maps a cross-attention module to its precomputed context K/V
_XKV = {"reps": 0, "pre": {}}


def install_cross_attn_kv() -> None:
    """Compute the cross-attention K/V of the text context once instead of per step.

    The action expert's cross-attention projects the same context (``text_embedding`` of the condition's
    text) in every layer, every denoising step and every stacked step of a batched log-prob call. In a
    batched call the context is ``W`` copies of the condition's, so K/V are computed on the first copy and
    repeated (gradients sum over the copies); the rollout's no-grad log-probs and the training forward
    take this same path, so they still match bit for bit. Rollout denoising reads per-layer K/V computed
    once per condition (see ``install_action_velocity_graphs``); the deterministic eval, whose condition is
    ``group_size`` times larger, computes them inside its graphs instead of keeping buffers that size.
    Results are no longer bit-identical to the unpatched model: the projections run on fewer rows.
    ``SIMWAM_GRPO_XATTN_KV=0`` turns it off.
    """
    if not _switch("SIMWAM_GRPO_XATTN_KV", "1"):
        return
    import torch
    from simwam.models.wan22 import wan_video_dit as wvd

    if getattr(wvd.CrossAttention.forward, "_xkv", False):
        return
    original = wvd.CrossAttention.forward
    stats = {"pre": 0, "dedup": 0, "full": 0, "grouped": 0}
    # SIMWAM_GRPO_XATTN_GROUPED: a batched call attends each of the W step groups to the one copy of the context
    # K/V instead of repeating K/V W times (no concatenation, W times less K/V read); each query row sees the
    # same keys and values as before, so the output is the same bit for bit. "nograd" (default) does this in
    # the no-grad calls only (the rollout's log-probs): grad-enabled ones would run W attention backwards and
    # their summed gradients cost about as much as the forward saves. "1" groups every batched call, "0" none.
    grouped_mode = os.environ.get("SIMWAM_GRPO_XATTN_GROUPED", "nograd").strip().lower()
    _switch("SIMWAM_GRPO_XATTN_GROUPED", "nograd")
    fanout = _fanout_function()

    def forward(self, x, ctx, ctx_mask=None):
        pre = _XKV["pre"].get(id(self))
        reps = _XKV["reps"]
        if pre is not None and pre[0].shape[0] == ctx.shape[0]:
            k, v = pre
            stats["pre"] += 1
        elif (
            reps > 1
            and ctx.shape[0] % reps == 0
            and _RT["SIMWAM_GRPO_XATTN_GROUPED"]
            and (grouped_mode != "nograd" or not torch.is_grad_enabled())
            and (ctx_mask is None or ctx_mask.shape[0] in (1, ctx.shape[0]))
        ):
            rows = ctx.shape[0] // reps
            base = ctx[:rows]
            # each group gets its rows of a per-sample mask (a broadcast mask as it is)
            masks = (
                [ctx_mask] * reps
                if ctx_mask is None or ctx_mask.shape[0] == 1
                else list(ctx_mask.split(rows, dim=0))
            )
            kb, vb = self.norm_k(self.k(base)), self.v(base)
            if torch.is_grad_enabled() and (kb.requires_grad or vb.requires_grad):
                # the copies' gradients are summed in the order the concatenation's backward adds them
                ks, vs = fanout.apply(kb, reps), fanout.apply(vb, reps)
            else:
                ks, vs = [kb] * reps, [vb] * reps
            qs = self.norm_q(self.q(x)).split(rows, dim=0)
            out = torch.cat(
                [
                    wvd.flash_attention(
                        q=qs[i],
                        k=ks[i],
                        v=vs[i],
                        num_heads=self.num_heads,
                        ctx_mask=masks[i],
                    )
                    for i in range(reps)
                ],
                dim=0,
            )
            stats["grouped"] += 1
            return self.o(out)
        elif reps > 1 and ctx.shape[0] % reps == 0:
            base = ctx[: ctx.shape[0] // reps]
            k = torch.cat([self.norm_k(self.k(base))] * reps, dim=0)
            v = torch.cat([self.v(base)] * reps, dim=0)
            stats["dedup"] += 1
        else:
            stats["full"] += 1
            return original(self, x, ctx, ctx_mask)
        q = self.norm_q(self.q(x))
        out = wvd.flash_attention(
            q=q, k=k, v=v, num_heads=self.num_heads, ctx_mask=ctx_mask
        )
        return self.o(out)

    forward._xkv = True
    _STATS["xattn_kv"] = stats
    wvd.CrossAttention.forward = forward

    from simwam.trainer_grpo import SimWAMGRPOTrainer

    eval_original = SimWAMGRPOTrainer._eval_deterministic

    def eval_deterministic(self):
        # the eval's condition is group_size times the rollout's: its per-condition K/V buffers would stay
        # allocated for the rest of the run (6 GB per rank on NAVSIM), so the eval computes them inside its graphs
        _XKV["no_pre"] = True
        try:
            return eval_original(self)
        finally:
            _XKV["no_pre"] = False

    SimWAMGRPOTrainer._eval_deterministic = eval_deterministic
    logger.info(
        "cross-attention K/V of the context: once per condition / per stacked batch"
    )


def _xattn_precompute(model, cond, use_ref, shared):
    """Per-layer cross-attention K/V of ``cond``'s context for no-grad calls, in buffers shared per shape and
    expert (refilled when another condition or new LoRA weights use them)."""
    import torch

    expert = model.ref_action_expert if use_ref else model.action_expert
    blocks = list(expert.blocks)
    ver = tuple(p._version for b in blocks for p in b.cross_attn.parameters())
    ctx_in = cond["context"]
    key = (bool(use_ref), tuple(ctx_in.shape), ctx_in.dtype)
    entry = shared.get(key)
    tag = cond.get("_xkv_tag")
    if tag is None:
        shared["_serial"] = shared.get("_serial", 0) + 1
        tag = cond["_xkv_tag"] = shared["_serial"]
    if entry is not None and entry["owner"] == (tag, ver):
        return entry["bufs"]
    with torch.no_grad():
        ctx = expert.text_embedding(ctx_in)
        if entry is None:
            bufs = []
            for b in blocks:
                bufs += [b.cross_attn.norm_k(b.cross_attn.k(ctx)), b.cross_attn.v(ctx)]
            entry = shared[key] = {"bufs": bufs, "owner": None}
        else:
            for i, b in enumerate(blocks):
                entry["bufs"][2 * i].copy_(b.cross_attn.norm_k(b.cross_attn.k(ctx)))
                entry["bufs"][2 * i + 1].copy_(b.cross_attn.v(ctx))
    entry["owner"] = (tag, ver)
    return entry["bufs"]


def _kv_shared(t) -> bool:
    return bool(_KV_SHARE["ptrs"]) and t.data_ptr() in _KV_SHARE["ptrs"]


def _copy_changed(dst, src) -> int:
    """Copy each source into its static tensor unless they are the same memory; returns the bytes written."""
    pairs = [(d, s) for d, s in zip(dst, src) if d.data_ptr() != s.data_ptr()]
    if pairs:
        import torch

        torch._foreach_copy_([d for d, _ in pairs], [s for _, s in pairs])
    return sum(d.numel() * d.element_size() for d, _ in pairs)


def _chunk_active(x) -> bool:
    sizes = _CHUNK["sizes"]
    return sizes is not None and x.dim() >= 2 and x.shape[0] == sum(sizes)


def _install_chunked_ops() -> None:
    """Run the GEMMs of a batched call once per original step.

    While ``_CHUNK["sizes"]`` holds the per-step batch sizes, every ``nn.Linear``, LoRA matmul and
    Lumen bf16 GEMM whose input has that total batch runs once per step on its slice and the
    outputs are concatenated. The GEMMs then have the shapes and strides of the unbatched path,
    so they pick the same kernels, and autograd accumulates each LoRA weight gradient from the
    same per-step GEMMs in the same order. ``_CHUNK["views"]`` maps ``id(weight)`` to per-step
    inputs that replace the slices: the action encoder is fed ``chain[:, k]``, a non-contiguous
    view, which ``F.linear`` computes as a matmul plus a separate bias add.
    ``_CHUNK["ops"]`` can add ``rmsnorm`` and ``attn`` (SDPA) to the per-step ops.
    """
    import torch
    import torch.nn.functional as F
    from simwam.models.wan22 import wan_video_dit as wvd
    from simwam.models.wan22.lora import LoRALinear
    from torch import nn

    if getattr(nn.Linear.forward, "_chunked", False):
        return

    def pieces(x, weight=None):
        views = _CHUNK["views"]
        if views is not None and weight is not None and id(weight) in views:
            return views[id(weight)]
        return torch.split(x, _CHUNK["sizes"], dim=0)

    linear_forward = nn.Linear.forward

    def linear(self, x):
        if not _chunk_active(x):
            return linear_forward(self, x)
        return torch.cat(
            [linear_forward(self, xc) for xc in pieces(x, self.weight)], dim=0
        )

    lora_forward = LoRALinear.forward

    def lora(self, x):
        if not _chunk_active(x):
            return lora_forward(self, x)
        out = self.base(x)
        parts = [
            (self.lora_dropout(xc) @ self.lora_A.t()) @ self.lora_B.t()
            for xc in pieces(x)
        ]
        return out + self.scaling * torch.cat(parts, dim=0)

    rms_forward = wvd.RMSNorm.forward

    def rms(self, x):
        if "rmsnorm" not in _CHUNK["ops"] or not _chunk_active(x):
            return rms_forward(self, x)
        return torch.cat([rms_forward(self, xc) for xc in pieces(x)], dim=0)

    sdpa = F.scaled_dot_product_attention

    def chunked_sdpa(query, key, value, attn_mask=None, *args, **kwargs):
        if "attn" not in _CHUNK["ops"] or not _chunk_active(query):
            return sdpa(query, key, value, attn_mask, *args, **kwargs)
        sizes = _CHUNK["sizes"]
        qs, ks, vs = (torch.split(t, sizes, dim=0) for t in (query, key, value))
        if (
            attn_mask is not None
            and attn_mask.dim() == 4
            and attn_mask.shape[0] == query.shape[0]
        ):
            ms = torch.split(attn_mask, sizes, dim=0)
        else:
            ms = [attn_mask] * len(sizes)
        return torch.cat(
            [sdpa(q, k, v, m, *args, **kwargs) for q, k, v, m in zip(qs, ks, vs, ms)],
            dim=0,
        )

    linear._chunked = True
    nn.Linear.forward = linear
    LoRALinear.forward = lora
    wvd.RMSNorm.forward = rms
    F.scaled_dot_product_attention = chunked_sdpa


def install_batched_logprobs() -> None:
    """Score all stochastic steps of a chain with one grad-enabled ``action_velocity`` call.

    ``action_chain_logprobs`` calls the action expert once per stochastic step (3 by default),
    each on the same ``B*G`` samples. With gradients on, the steps are stacked along the batch
    and the expert runs once on ``W*B*G`` samples, so the element-wise kernels of its forward
    and backward launch once instead of ``W`` times. The GEMMs still run once per step (see
    ``_install_chunked_ops``), which keeps the result bit-identical to the unbatched path: a
    single GEMM over ``W*B*G`` rows picks other kernels, and its LoRA weight gradient would be
    one reduction instead of ``W`` GEMMs summed in bf16. The per-step SDE mean, std, clamping and
    reduction are unchanged. No-grad calls (old and reference log-probs) keep the original path,
    which the CUDA graphs already make cheap. Only the rigorous-SDE, unmerged path is batched.
    ``SIMWAM_GRPO_BATCHED_LOGP=0`` turns this off; ``SIMWAM_GRPO_BATCHED_CHUNK`` adds ``rmsnorm``
    and/or ``attn`` to the per-step ops; ``SIMWAM_GRPO_BATCHED_LOGP_VERIFY=1`` also runs the
    unbatched path on every call and compares outputs and LoRA gradients bit for bit.
    Not bit-identical, on by default: ``SIMWAM_GRPO_BATCHED_GEMM`` runs each GEMM once over all
    steps (no per-step split); ``SIMWAM_GRPO_BATCHED_LOGP_NOGRAD`` batches the no-grad calls (the
    rollout's old and reference log-probs) the same way, so they take the training path and the
    rollout's log-probs match the first inner update's. Set both to ``0`` for the per-step path.
    ``SIMWAM_GRPO_SHARED_KV`` (on; ``0`` turns it off) keeps the condition repeated ``W`` times (video K/V,
    context) in one set of buffers per shape instead of one copy per condition plus one per CUDA graph that
    reads it.
    """
    if os.environ.get("SIMWAM_GRPO_BATCHED_LOGP", "1").strip().lower() in _OFF:
        return
    import math

    import torch
    from simwam.models.wan22.simwam_grpo import ActionGRPOMixin
    from torch.distributions import Normal

    if getattr(ActionGRPOMixin.action_chain_logprobs, "_batched", False):
        return
    _install_chunked_ops()
    _CHUNK["ops"] = frozenset(
        x.strip()
        for x in os.environ.get("SIMWAM_GRPO_BATCHED_CHUNK", "").split(",")
        if x.strip()
    )
    verify = os.environ.get("SIMWAM_GRPO_BATCHED_LOGP_VERIFY", "0") == "1"
    one_gemm = (
        os.environ.get("SIMWAM_GRPO_BATCHED_GEMM", "1").strip().lower() not in _OFF
    )
    nograd = (
        os.environ.get("SIMWAM_GRPO_BATCHED_LOGP_NOGRAD", "1").strip().lower()
        not in _OFF
    )
    share = _switch("SIMWAM_GRPO_SHARED_KV", "1")
    train_slot = share and _switch("SIMWAM_GRPO_KV_SLOT_TRAIN", "1")
    shared, share_serial = {}, [0]
    stats = {
        "batched": 0,
        "batched_nograd": 0,
        "fwd_mismatch": 0,
        "grad_mismatch": 0,
        "grad_checked": 0,
        "max_grad_diff": 0.0,
        "shared_bufs": 0,
        "shared_fills": 0,
    }
    original = ActionGRPOMixin.action_chain_logprobs

    def shared_repeat(cond, w):
        # the repeated K/V and context live in one set of buffers per shape, shared by every condition and
        # read in place by the CUDA graphs; the buffers record which condition they hold and are refilled
        # (the same concatenation, written with out=) when another one is used
        key = f"_batched_logp_x{w}"
        tag = cond.get("_kv_share_tag")
        if tag is None:
            share_serial[0] += 1
            tag = cond["_kv_share_tag"] = share_serial[0]
        src = [t for layer in cond["video_kv_cache"] for t in (layer["k"], layer["v"])]
        src += [cond["context"], cond["context_mask"]]
        sig = (w, tuple((tuple(t.shape), t.dtype, str(t.device)) for t in src))
        entry = shared.get(sig)
        if entry is None:
            n_kv = 2 * len(cond["video_kv_cache"])
            sv = int(cond.get("video_seq_len", -1))
            sa = (
                int(cond["attention_mask"].shape[0]) - sv
                if torch.is_tensor(cond.get("attention_mask"))
                else 0
            )
            bufs = []
            for i, t in enumerate(src):
                rows = t.shape[0] * w
                if (
                    train_slot
                    and i < n_kv
                    and t.dim() == 3
                    and t.shape[1] == sv
                    and sa > 0
                ):
                    # the training graphs' per-layer concatenation then writes only the action rows
                    full = torch.empty(
                        (rows, sv + sa, t.shape[2]), dtype=t.dtype, device=t.device
                    )
                    b = full[:, :sv]
                    _KV_TRAIN_SLOTS[b.data_ptr()] = (full, sv)
                else:
                    b = torch.empty(
                        (rows, *t.shape[1:]), dtype=t.dtype, device=t.device
                    )
                bufs.append(b)
            entry = shared[sig] = {"bufs": bufs, "owner": None}
            _KV_SHARE["ptrs"].update(b.data_ptr() for b in bufs)
            stats["shared_bufs"] += len(bufs)
        if entry["owner"] != tag:
            for b, t in zip(entry["bufs"], src):
                if b.is_contiguous():
                    torch.cat([t] * w, dim=0, out=b)
                else:
                    for j in range(w):
                        b[j * t.shape[0] : (j + 1) * t.shape[0]].copy_(t)
            entry["owner"] = tag
            stats["shared_fills"] += 1
        rep = cond.get(key)
        if rep is None:
            bufs, n = entry["bufs"], len(cond["video_kv_cache"])
            rep = dict(cond)
            rep.pop("_cuda_graph_tag", None)
            rep.pop("_kv_share_tag", None)
            rep["video_kv_cache"] = [
                {"k": bufs[2 * i], "v": bufs[2 * i + 1]} for i in range(n)
            ]
            rep["context"], rep["context_mask"] = bufs[2 * n], bufs[2 * n + 1]
            cond[key] = rep
        return rep

    if share:
        _SHARED_KV["repeat"] = shared_repeat

    def repeat_cond(cond, w):
        if share:
            return shared_repeat(cond, w)
        key = f"_batched_logp_x{w}"
        rep = cond.get(key)
        if rep is None:
            rep = dict(cond)
            rep.pop("_cuda_graph_tag", None)
            rep["video_kv_cache"] = [
                {
                    "k": torch.cat([layer["k"]] * w, dim=0),
                    "v": torch.cat([layer["v"]] * w, dim=0),
                }
                for layer in cond["video_kv_cache"]
            ]
            rep["context"] = torch.cat([cond["context"]] * w, dim=0)
            rep["context_mask"] = torch.cat([cond["context_mask"]] * w, dim=0)
            cond[key] = rep
        return rep

    def batched(self, cond, chain, timesteps, deltas, steps, use_ref, return_terms):
        sched = self.infer_action_scheduler
        device = self.device
        dtype = getattr(self, "grpo_action_dtype", self.torch_dtype)
        batch_size = int(chain.shape[0])
        expert = self.ref_action_expert if use_ref else self.action_expert
        x_views = [chain[:, k] for k in steps]
        x_all = torch.cat(x_views, dim=0)
        t_all = torch.cat(
            [
                timesteps[k]
                .to(device=device, dtype=dtype)
                .reshape(1)
                .expand(batch_size)
                for k in steps
            ]
        )
        if not one_gemm:
            _CHUNK["sizes"] = [batch_size] * len(steps)
            _CHUNK["views"] = {id(expert.action_encoder.weight): x_views}
        if _RT.get("SIMWAM_GRPO_XATTN_KV"):
            _XKV["reps"] = len(steps)
        try:
            v_all = self.action_velocity(
                x_all, t_all, repeat_cond(cond, len(steps)), use_ref=use_ref
            )
        finally:
            _XKV["reps"] = 0
            _CHUNK["sizes"] = None
            _CHUNK["views"] = None
        logps, means, vels, stds = [], [], [], []
        for i, k in enumerate(steps):
            x_k = chain[:, k]
            v = v_all[i * batch_size : (i + 1) * batch_size]
            x_next = chain[:, k + 1]
            sigma_k = float(timesteps[k].item()) / float(sched.num_train_timesteps)
            mean_f32, std = self._sde_mean_std(x_k, v, sigma_k, float(deltas[k].item()))
            mean = mean_f32.to(dtype)
            dist = Normal(
                mean.float(), torch.tensor(std, device=device, dtype=torch.float32)
            )
            if self.grpo_logprob_clamp_mode == "relative":
                peak = -math.log(std) - 0.5 * math.log(2.0 * math.pi)
                lo, hi = peak - self.grpo_logprob_clamp_width, peak
            else:
                lo, hi = -5.0, 2.0
            logps.append(
                dist.log_prob(x_next.float()).clamp(min=lo, max=hi).mean(dim=(1, 2))
            )
            if return_terms:
                means.append(mean_f32)
                vels.append(v.float())
                stds.append(std)
        logp = torch.stack(logps, dim=1)
        if not return_terms:
            return logp
        return logp, {
            "mean": torch.stack(means, dim=1),
            "vel": torch.stack(vels, dim=1),
            "std": torch.tensor(stds, device=device, dtype=torch.float32),
        }

    def probe(out, gen):
        logp, terms = out
        total = (
            logp * torch.randn(logp.shape, generator=gen, device=logp.device)
        ).sum()
        for key in ("mean", "vel"):
            t = terms[key]
            total = (
                total + (t * torch.randn(t.shape, generator=gen, device=t.device)).sum()
            )
        return total

    def check(self, args, steps, use_ref, new):
        expert = self.ref_action_expert if use_ref else self.action_expert
        params = [p for p in expert.parameters() if p.requires_grad]
        cond, chain, timesteps, deltas = args
        ref = original(
            self,
            cond,
            chain,
            timesteps,
            deltas,
            stoch_idx=steps,
            use_ref=use_ref,
            return_terms=True,
        )
        fwd_ok = torch.equal(ref[0], new[0]) and all(
            torch.equal(ref[1][k], new[1][k]) for k in ref[1]
        )
        stats["fwd_mismatch"] += int(not fwd_ok)
        if params:
            dev = new[0].device
            g_ref = torch.autograd.grad(
                probe(ref, torch.Generator(device=dev).manual_seed(1234)),
                params,
                allow_unused=True,
            )
            g_new = torch.autograd.grad(
                probe(new, torch.Generator(device=dev).manual_seed(1234)),
                params,
                allow_unused=True,
                retain_graph=True,
            )
            bad, worst = 0, 0.0
            for a, b in zip(g_ref, g_new):
                if a is None or b is None:
                    bad += int((a is None) != (b is None))
                    continue
                if not torch.equal(a, b):
                    bad += 1
                    worst = max(worst, float((a.float() - b.float()).abs().max()))
            stats["grad_checked"] += 1
            stats["grad_mismatch"] += int(bad > 0)
            stats["max_grad_diff"] = max(stats["max_grad_diff"], worst)
            logger.info(
                "batched logp verify: forward bit-identical=%s, LoRA grads differing=%d/%d (max %.3g)",
                fwd_ok,
                bad,
                len(params),
                worst,
            )

    def action_chain_logprobs(
        self,
        cond,
        chain,
        timesteps,
        deltas,
        stoch_idx=None,
        use_ref=False,
        return_terms=False,
    ):
        steps = self._normalize_stoch_idx(stoch_idx, int(timesteps.shape[0]))
        expert = self.ref_action_expert if use_ref else self.action_expert
        grad = torch.is_grad_enabled()
        if (
            (not grad and not nograd)
            or getattr(self, "grpo_merge_sde_window", False)
            or self.grpo_sde_mode != "rigorous"
            or len(steps) < 2
            or (self.training and getattr(expert, "use_gradient_checkpointing", False))
        ):
            return original(
                self,
                cond,
                chain,
                timesteps,
                deltas,
                stoch_idx=stoch_idx,
                use_ref=use_ref,
                return_terms=return_terms,
            )
        stats["batched" if grad else "batched_nograd"] += 1
        if not grad:
            return batched(
                self, cond, chain, timesteps, deltas, steps, use_ref, return_terms
            )
        if verify:
            new = batched(self, cond, chain, timesteps, deltas, steps, use_ref, True)
            check(self, (cond, chain, timesteps, deltas), steps, use_ref, new)
            return new if return_terms else new[0]
        return batched(
            self, cond, chain, timesteps, deltas, steps, use_ref, return_terms
        )

    action_chain_logprobs._batched = True
    action_chain_logprobs.original = original
    action_chain_logprobs.stats = stats
    _STATS["batched_logp"] = stats
    ActionGRPOMixin.action_chain_logprobs = action_chain_logprobs
    logger.info(
        "action_chain_logprobs runs the grad-enabled steps in one action_velocity call (per-step ops: %s, "
        "verify=%s, no-grad calls batched=%s)",
        sorted(_CHUNK["ops"] | (set() if one_gemm else {"gemm"})),
        verify,
        nograd,
    )


_PDM_WORKER = {}


def _pdm_worker_init(cls, args, kwargs, barrier=None):
    logging.getLogger().setLevel(logging.WARNING)
    _PDM_WORKER["reward"] = cls(*args, **kwargs)
    _PDM_WORKER["cache"] = {}
    _PDM_WORKER["barrier"] = barrier


def _pdm_cache_put(cache, token, value):
    cache[token] = value
    # a long run sees each token rarely; keep only the latest ones instead of every token in every worker
    while len(cache) > 8:
        cache.pop(next(iter(cache)))


_PDM_PREFETCH = {"on": False, "tokens": None}


def _pdm_pool(reward, workers):
    """The reward's persistent worker pool (created on first use), with the warm-up barrier when prefetching."""
    pool = reward.__dict__.get("_pool")
    if pool is None:
        import multiprocessing as mp

        ctx = mp.get_context("spawn")
        barrier = ctx.Barrier(workers) if _PDM_PREFETCH["on"] else None
        args, kwargs = reward._pool_init_args
        pool = reward._pool = ctx.Pool(
            workers,
            initializer=_pdm_worker_init,
            initargs=(type(reward), args, kwargs, barrier),
        )
        reward._pool_workers = workers
    return pool


def _pdm_worker_warm(token):
    """Load ``token``'s metric cache into this worker ahead of its scoring (SIMWAM_GRPO_PDM_PREFETCH); the
    barrier makes the pool's ``workers`` warm tasks land on distinct workers."""
    import time

    reward, cache = _PDM_WORKER["reward"], _PDM_WORKER["cache"]
    t0 = t1 = time.perf_counter()
    broken = False
    try:
        if token not in cache and reward.available(token):
            _pdm_cache_put(
                cache, token, reward.metric_cache_loader.get_from_token(token)
            )
        t1 = time.perf_counter()
        barrier = _PDM_WORKER.get("barrier")
        if barrier is not None:
            broken = barrier.broken
            barrier.wait(timeout=2)
    except Exception:  # noqa: BLE001  warming is best effort
        broken = True
    # load and barrier seconds, whether the barrier was broken, and when the task finished (wall clock)
    return (t1 - t0, time.perf_counter() - t1, broken, time.time())


def _pdm_worker_score(task):
    token, poses = task
    reward = _PDM_WORKER["reward"]
    if not reward.available(token):
        return ("missing",)
    import time

    start = time.time()
    t0 = time.perf_counter()
    cache = _PDM_WORKER["cache"]
    metric_cache = cache.get(token)
    if metric_cache is None:
        metric_cache = reward.metric_cache_loader.get_from_token(token)
        _pdm_cache_put(cache, token, metric_cache)
    t1 = time.perf_counter()
    reward._true_pdms, reward._submetric_rows = [], []
    try:
        value = reward.score(poses, metric_cache)
    except Exception as exc:  # noqa: BLE001 - same fallback as score_batch
        return ("failed", str(exc))
    # load and simulation seconds and the start time (wall clock) ride along; collectors that predate them ignore
    # the extra fields
    return (
        "ok",
        value,
        reward._true_pdms[-1],
        reward._submetric_rows[-1],
        (t1 - t0, time.perf_counter() - t1),
        start,
    )


def install_parallel_pdm_reward() -> None:
    """Score the trajectories of one ``score_batch`` call in a process pool.

    ``NavSimPDMReward.score_batch`` runs the closed-loop PDM simulation for each of the
    ``B*G`` trajectories one after another on the trainer's CPU thread. The scores are
    independent and deterministic, so they are computed by a persistent pool of spawned
    workers, each holding its own reward object built with the same arguments, and are
    reassembled in order together with the failure counters and per-sample sub-metrics.
    ``SIMWAM_GRPO_PDM_WORKERS`` sets the pool size (default 8, ``0`` turns this off).
    """
    workers = int(os.environ.get("SIMWAM_GRPO_PDM_WORKERS", "8") or 0)
    if workers <= 0:
        return

    import numpy as np
    import torch
    from simwam.datasets.navsim.pdm_reward import _SUBMETRIC_COLUMNS, NavSimPDMReward

    if getattr(NavSimPDMReward.score_batch, "_parallel", False):
        return
    init = NavSimPDMReward.__init__
    serial = NavSimPDMReward.score_batch

    def __init__(self, *args, **kwargs):
        init(self, *args, **kwargs)
        self._pool_init_args = (args, kwargs)

    def score_batch(self, abs_poses, tokens, metric_cache_map=None, device=None):
        if (
            metric_cache_map is not None
            or len(tokens) < 2
            or not hasattr(self, "_pool_init_args")
        ):
            return serial(
                self,
                abs_poses,
                tokens,
                metric_cache_map=metric_cache_map,
                device=device,
            )
        pool = _pdm_pool(self, workers)
        if isinstance(abs_poses, torch.Tensor):
            if device is None:
                device = abs_poses.device
            poses_np = abs_poses.detach().to(device="cpu", dtype=torch.float32).numpy()
        else:
            poses_np = np.asarray(abs_poses, dtype=np.float32)
        if device is None:
            device = torch.device("cpu")
        results = pool.map(
            _pdm_worker_score, [(t, poses_np[i]) for i, t in enumerate(tokens)]
        )
        self.last_num_total = len(tokens)
        self.last_num_missing = 0
        self.last_num_failed = 0
        self._true_pdms, self._submetric_rows = [], []
        nan_row = {name: float("nan") for name in _SUBMETRIC_COLUMNS}
        rewards = []
        for token, res in zip(tokens, results):
            if res[0] == "ok":
                self._true_pdms.append(res[2])
                self._submetric_rows.append(res[3])
                rewards.append(res[1])
                continue
            if res[0] == "missing":
                self.last_num_missing += 1
            else:
                self.last_num_failed += 1
                logger.warning("PDM scoring failed for token %s: %s", token, res[1])
            rewards.append(self.failure_reward)
            self._submetric_rows.append(dict(nan_row))
        return torch.tensor(rewards, device=device, dtype=torch.float32)

    __init__._parallel = True
    score_batch._parallel = True
    score_batch.serial = serial
    NavSimPDMReward.__init__ = __init__
    NavSimPDMReward.score_batch = score_batch
    logger.info("PDM rewards are scored by %d worker processes", workers)


def _emulate_eager_casts() -> None:
    # inductor keeps fused intermediates in fp32 by default; emulate the bf16 roundings eager does
    import torch._inductor.config as inductor_config

    if hasattr(inductor_config, "emulate_precision_casts"):
        inductor_config.emulate_precision_casts = True


def install_aiter_rmsnorm() -> None:
    """SimWAM ``RMSNorm`` on AITER's CK ``rms_norm``: one fused launch instead of the eager chain.

    The kernel normalises and multiplies by the weight in one pass, without the bf16 rounding
    eager applies before the weight multiply, so it is not bit-identical. It has no backward:
    grad-enabled calls go through an autograd Function whose backward computes the input
    gradient from the RMSNorm formula in fp32 (the norm weights are frozen here; a weight
    gradient is computed too if one is needed). Only bf16 with the widths checked below.
    ``SIMWAM_GRPO_AITER_RMSNORM=0`` turns it off. With ``SIMWAM_GRPO_TRITON_RMSNORM_BWD``
    (default ``1``) the input gradient is AITER's Triton ``rms_norm_backward`` in one launch,
    computing 1 / rms in the kernel and no weight gradient; ``0`` uses the chain of fp32
    element-wise and reduction kernels instead.
    """
    if os.environ.get("SIMWAM_GRPO_AITER_RMSNORM", "1").strip().lower() in _OFF:
        return
    _switch("SIMWAM_GRPO_TRITON_RMSNORM_BWD", "1")
    import torch
    from simwam.models.wan22 import wan_video_dit as wvd

    if getattr(wvd.RMSNorm.forward, "_aiter", False):
        return
    previous = wvd.RMSNorm.forward
    widths = {3072}
    state = {"rms": None}

    class _RMSNorm(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, weight, eps):
            ctx.save_for_backward(x, weight)
            ctx.eps = eps
            return state["rms"](x, weight, eps)

        @staticmethod
        def backward(ctx, grad):
            x, weight = ctx.saved_tensors
            if _RT["SIMWAM_GRPO_TRITON_RMSNORM_BWD"] and not ctx.needs_input_grad[1]:
                from aiter.ops.triton.normalization.rmsnorm import rms_norm_backward

                n = x.shape[-1]
                dx, _ = rms_norm_backward(
                    grad.reshape(-1, n),
                    x.reshape(-1, n),
                    weight,
                    ctx.eps,
                    need_weight_grad=False,
                )
                return dx.view(x.shape), None, None
            xf = x.float()
            gw = grad.float() * weight.float()
            r = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + ctx.eps)
            dx = r * gw - xf * r.pow(3) * (gw * xf).mean(dim=-1, keepdim=True)
            dw = None
            if ctx.needs_input_grad[1]:
                dw = (
                    (grad.float() * xf * r)
                    .reshape(-1, x.shape[-1])
                    .sum(dim=0)
                    .to(weight.dtype)
                )
            return dx.to(x.dtype), dw, None

    def forward(self, x):
        if (
            x.dtype != torch.bfloat16
            or self.weight.dtype != torch.bfloat16
            or x.shape[-1] not in widths
        ):
            return previous(self, x)
        if state["rms"] is None:
            # imported on first use, after the trainer has set the device
            from aiter.ops.rmsnorm import rms_norm

            state["rms"] = rms_norm
        x = x.contiguous()
        if torch.is_grad_enabled() and (x.requires_grad or self.weight.requires_grad):
            return _RMSNorm.apply(x, self.weight, float(self.eps))
        return state["rms"](x, self.weight, float(self.eps))

    forward._aiter = True
    wvd.RMSNorm.forward = forward
    logger.info("SimWAM RMSNorm runs on AITER's CK rms_norm")


def install_compiled_rmsnorm() -> None:
    """Compile SimWAM's own ``RMSNorm.forward`` into fused kernels (forward and backward).

    Only ``simwam.models.wan22.wan_video_dit.RMSNorm`` is replaced; Lumen's class-name based
    ``lumen_norm`` is not used, because it would also swap the affine-free ``LayerNorm``s.
    The fused kernels are not bit-identical to eager (log-probs differ by ~0.02-0.03%), so this
    is off by default; ``SIMWAM_GRPO_COMPILE_RMSNORM=1`` turns it on. With ``rmsnorm`` in
    ``SIMWAM_GRPO_BATCHED_CHUNK`` the compiled function runs once per original step.
    """
    if os.environ.get("SIMWAM_GRPO_COMPILE_RMSNORM", "0").strip().lower() in _OFF:
        return
    import torch
    from simwam.models.wan22.wan_video_dit import RMSNorm

    if getattr(RMSNorm.forward, "_compiled", False):
        return
    _emulate_eager_casts()

    @torch.compile(dynamic=None)
    def rmsnorm(x, weight, eps: float):
        dtype = x.dtype
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(
            dtype
        ) * weight

    def forward(self, x):
        if "rmsnorm" in _CHUNK["ops"] and _chunk_active(x):
            return torch.cat(
                [
                    rmsnorm(xc, self.weight, self.eps)
                    for xc in torch.split(x, _CHUNK["sizes"], dim=0)
                ],
                dim=0,
            )
        return rmsnorm(x, self.weight, self.eps)

    forward._compiled = True
    RMSNorm.forward = forward
    logger.info("SimWAM RMSNorm runs through torch.compile")


def install_fused_lora_add() -> None:
    """``LoRALinear.forward`` adds the scaled adapter output with one ``torch.add(alpha=)``.

    SimWAM computes ``out + self.scaling * lora`` as a multiply and an add. With the
    default ``alpha / r = 2.0`` the scale is a power of two, so ``torch.add(out, lora,
    alpha=scaling)`` rounds the same way. Inside a batched log-prob call the LoRA matmuls
    still run once per original step (as in ``install_batched_logprobs``), so the weight
    gradients come from the same per-step GEMMs. ``SIMWAM_GRPO_FUSED_LORA=0`` turns it off.

    With ``SIMWAM_GRPO_LORA_CAT`` (default ``1``; ``0`` turns it off), after ``configure_grpo`` each adapter's
    ``A`` is stored right below the frozen base weight in one tensor ``[W; A]`` (the parameters become views of
    it, so the optimizer's in-place
    updates land there), and the forward is one GEMM over ``[W; A]`` that gives the base output and ``x @ A.T``
    together, then one kernel adding ``scaling * mid @ B.T`` (AITER's ``fused_gemm_a16w16_mul_add``, through ``aiter_fusions.lora_linear``): two kernels per
    adapted layer instead of four. Not bit-identical to the separate GEMMs; rollout and training take the same
    path.
    """
    if not _switch("SIMWAM_GRPO_FUSED_LORA", "1"):
        return
    import torch
    from simwam.models.wan22.lora import LoRALinear

    if getattr(LoRALinear.forward, "_fused_add", False):
        return
    previous = LoRALinear.forward
    # SIMWAM_GRPO_LORA_ADDMM=1: the second LoRA GEMM accumulates into the base output (addmm, beta=1), so the
    # scaled add happens inside the GEMM in fp32 with one rounding instead of as a separate bf16 kernel
    _switch("SIMWAM_GRPO_LORA_ADDMM", "0")
    lora_cat = _switch("SIMWAM_GRPO_LORA_CAT", "1")
    # SIMWAM_GRPO_LORA_NOGRAD_SKIP (default 1): the no-grad calls (rollout, log-probs, eval) keep nothing for a
    # backward; autograd's needs_input_grad follows requires_grad even under no_grad, so they otherwise saved a copy
    _switch("SIMWAM_GRPO_LORA_NOGRAD_SKIP", "1")
    cat_stats = {"modules": 0, "skipped": 0, "calls": 0, "fallback": 0}

    def gemm(x2, w, b):
        return torch.nn.functional.linear(x2, w, b)

    def cat_setup(module):
        base, a = module.base, module.lora_A
        w = base.weight
        if not (
            w.is_cuda
            and w.dtype == torch.bfloat16
            and a.dtype == w.dtype
            and module.lora_B.is_contiguous()
            and isinstance(module.lora_dropout, torch.nn.Identity)
            and module.r in (16, 32, 64)
        ):
            cat_stats["skipped"] += 1
            return
        n = w.shape[0]
        with torch.no_grad():
            wa = torch.cat([w, a])
            ba = (
                None
                if base.bias is None
                else torch.cat([base.bias, base.bias.new_zeros(module.r)])
            )
        w.data = wa[:n]
        a.data = wa[n:]
        if ba is not None:
            base.bias.data = ba[:n]
        module._lora_cat = (wa, ba, wa.data_ptr(), wa[n:].data_ptr())
        cat_stats["modules"] += 1

    if lora_cat:
        from simwam.models.wan22.simwam_grpo import ActionGRPOMixin

        configure_previous = ActionGRPOMixin.configure_grpo

        def configure_grpo(self, grpo_cfg):
            configure_previous(self, grpo_cfg)
            # before any forward, so the CUDA graphs capture the final weight addresses
            for module in self.modules():
                if isinstance(module, LoRALinear):
                    cat_setup(module)
            logger.info(
                "SIMWAM_GRPO_LORA_CAT: %d LoRA layers on [W; A] (%d skipped)",
                cat_stats["modules"],
                cat_stats["skipped"],
            )

        ActionGRPOMixin.configure_grpo = configure_grpo
        _STATS["lora_cat"] = cat_stats

    def forward(self, x):
        if not _RT["SIMWAM_GRPO_FUSED_LORA"]:
            return previous(self, x)
        cat = self.__dict__.get("_lora_cat")
        if (
            cat is not None
            and _RT["SIMWAM_GRPO_LORA_CAT"]
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and not _chunk_active(x)
        ):
            if (
                self.base.weight.data_ptr() == cat[2]
                and self.lora_A.data_ptr() == cat[3]
            ):
                from examples.SimWAM_NAVSIM.aiter_fusions import lora_linear

                cat_stats["calls"] += 1
                save = None
                if _RT["SIMWAM_GRPO_LORA_NOGRAD_SKIP"]:
                    save = torch.is_grad_enabled() and (
                        x.requires_grad
                        or self.lora_A.requires_grad
                        or self.lora_B.requires_grad
                    )
                return lora_linear(
                    x,
                    self.lora_A,
                    self.lora_B,
                    cat[0],
                    cat[1],
                    self.scaling,
                    gemm,
                    save,
                )
            cat_stats["fallback"] += 1
        if _RT["SIMWAM_GRPO_LORA_ADDMM"] and not _chunk_active(x):
            out = self.base(x)
            mid = self.lora_dropout(x) @ self.lora_A.t()
            n = out.shape[-1]
            return torch.addmm(
                out.reshape(-1, n),
                mid.reshape(-1, mid.shape[-1]),
                self.lora_B.t(),
                alpha=self.scaling,
            ).view(out.shape)
        out = self.base(x)
        if _chunk_active(x):
            lora = torch.cat(
                [
                    (self.lora_dropout(xc) @ self.lora_A.t()) @ self.lora_B.t()
                    for xc in torch.split(x, _CHUNK["sizes"], dim=0)
                ],
                dim=0,
            )
        else:
            lora = (self.lora_dropout(x) @ self.lora_A.t()) @ self.lora_B.t()
        return torch.add(out, lora, alpha=self.scaling)

    forward._fused_add = True
    LoRALinear.forward = forward
    logger.info("LoRALinear adds the adapter with torch.add(alpha=scaling)")


def install_fused_modulate() -> None:
    """``modulate`` and ``GateModule`` with ``torch.addcmul``: one kernel fewer per call.

    SimWAM computes ``x * (1 + scale) + shift`` (three kernels) and ``x + gate * residual``
    (two). ``torch.addcmul(shift, x, 1 + scale)`` and ``torch.addcmul(x, gate, residual)`` do the
    multiply-add in one pass and round once, so they are not bit-identical; rollout and training
    use the same op, so they still agree with each other. ``SIMWAM_GRPO_FUSED_MODULATE=1`` turns
    it on.
    """
    if not _switch("SIMWAM_GRPO_FUSED_MODULATE", "0"):
        return
    import simwam.models.wan22.wan_video_dit as wvd
    import torch
    from simwam.models.wan22 import mot

    if getattr(wvd.modulate, "_addcmul", False):
        return
    original_modulate = wvd.modulate
    original_gate = wvd.GateModule.forward

    def modulate(x, shift, scale):
        if not _RT["SIMWAM_GRPO_FUSED_MODULATE"]:
            return original_modulate(x, shift, scale)
        return torch.addcmul(shift, x, 1 + scale)

    def gate_forward(self, x, gate, residual):
        if not _RT["SIMWAM_GRPO_FUSED_MODULATE"]:
            return original_gate(self, x, gate, residual)
        return torch.addcmul(x, gate, residual)

    modulate._addcmul = True
    wvd.modulate = modulate
    mot.modulate = modulate
    wvd.GateModule.forward = gate_forward
    logger.info("modulate and GateModule use torch.addcmul")


def install_triton_rope() -> None:
    """SimWAM's ``rope_apply`` on AITER's Triton RoPE, forward and backward.

    SimWAM rotates q and k in float64 complex arithmetic: a cast to float64, a complex
    multiply and a cast back, each a separate kernel, and the same again in the backward.
    Consecutive pairs of each head are rotated (GPT-J style), so AITER's cached-table RoPE
    (``_rope_cached_fwd`` / ``_rope_cached_bwd``, GPT-J, front half of the table reused)
    does it in one launch each way, in fp32 from the cos / sin of the table. The input and
    output stay ``[B, S, H*D]``; the kernel reads and writes them as strided ``[S, B, H, D]``
    views. Not bit-identical to the float64 path. Calls that are not bf16 on the GPU with a
    complex ``[S or 1, 1, D/2]`` table and a power-of-two head width keep SimWAM's function.
    ``SIMWAM_GRPO_TRITON_ROPE=0`` turns it off.
    """
    if not _switch("SIMWAM_GRPO_TRITON_ROPE", "1"):
        return
    import simwam.models.wan22.wan_video_dit as wvd
    import torch
    from simwam.models.wan22 import mot

    if getattr(wvd.rope_apply, "_triton", False):
        return
    original = wvd.rope_apply
    stats = {"triton": 0, "fallback": 0}
    tables = {}
    gptj = 1  # aiter.ops.triton.rope.rope.RotateStyle.GPTJ

    def cos_sin(freqs, seq):
        # fp32 tables [S, 1, 1, D/2] per (table, length); built eagerly before any capture
        key = (freqs.data_ptr(), tuple(freqs.shape), seq)
        hit = tables.get(key)
        if hit is None:
            fr = torch.view_as_real(freqs).float()
            hit = tuple(
                fr[..., i].unsqueeze(2).expand(seq, 1, 1, fr.shape[2]).contiguous()
                for i in (0, 1)
            )
            if not torch.cuda.is_current_stream_capturing():
                tables[key] = hit
        return hit

    def rotate(x, cos, sin, heads, backward):
        from aiter.ops.triton.rope import rope

        b, s, width = x.shape
        d = width // heads
        out = torch.empty((b, s, heads, d), dtype=x.dtype, device=x.device)
        fn = rope._rope_cached_bwd if backward else rope._rope_cached_fwd
        fn(
            x.view(b, s, heads, d).transpose(0, 1),
            out.transpose(0, 1),
            cos,
            sin,
            None,
            None,
            gptj,
            True,
            False,
            False,
        )
        return out.view(b, s, width)

    class _Rope(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, cos, sin, heads):
            ctx.save_for_backward(cos, sin)
            ctx.heads = heads
            return rotate(x, cos, sin, heads, backward=False)

        @staticmethod
        def backward(ctx, grad):
            cos, sin = ctx.saved_tensors
            return (
                rotate(grad.contiguous(), cos, sin, ctx.heads, True),
                None,
                None,
                None,
            )

    def rope_apply(x, freqs, num_heads):
        if not _RT["SIMWAM_GRPO_TRITON_ROPE"]:
            return original(x, freqs, num_heads)
        d = x.shape[-1] // num_heads if x.dim() == 3 else 0
        if (
            x.dtype != torch.bfloat16
            or not x.is_cuda
            or x.dim() != 3
            or not x.is_contiguous()
            or not torch.is_complex(freqs)
            or not freqs.is_cuda
            or freqs.dim() != 3
            or freqs.shape[1] != 1
            or freqs.shape[0] not in (1, x.shape[1])
            or d != 2 * freqs.shape[-1]
            or d & (d - 1)
        ):
            stats["fallback"] += 1
            return original(x, freqs, num_heads)
        cos, sin = cos_sin(freqs, x.shape[1])
        stats["triton"] += 1
        return _Rope.apply(x, cos, sin, num_heads)

    rope_apply._triton = True
    _STATS["triton_rope"] = stats
    wvd.rope_apply = rope_apply
    mot.rope_apply = rope_apply
    logger.info("rope_apply runs on AITER's Triton RoPE (fp32)")


def install_fused_ln_modulate() -> None:
    """``modulate(norm(x), shift, scale)`` of the DiT blocks as one Triton kernel each way.

    Before self-attention (``norm1``) and before the FFN (``norm2``) a block normalizes ``x`` with a LayerNorm
    without affine weights and modulates it with the timestep's shift and scale: a LayerNorm and three
    element-wise kernels, launch-bound on the action expert's 8 tokens per sample. AITER's
    ``fused_layernorm_indexed_adaln`` does it in fp32 with one bf16 rounding and its backward computes the
    input gradient in one kernel (``aiter_fusions.layernorm_modulate``; shift / scale gradients, when
    needed, in torch). ``MoT._build_expert_attention_io`` and
    ``MoT._apply_expert_post_block`` are replaced by copies that call it; any other norm or input keeps the
    original ops. Not bit-identical to them. ``SIMWAM_GRPO_FUSED_LN_MODULATE=0`` turns it off.
    """
    if not _switch("SIMWAM_GRPO_FUSED_LN_MODULATE", "1"):
        return
    import torch
    from simwam.models.wan22 import mot
    from torch import nn

    if getattr(mot.MoT._build_expert_attention_io, "_ln_mod", False):
        return
    stats = {"fused": 0, "fallback": 0}
    half = (torch.bfloat16, torch.float16)

    def ln_mod(norm, x, shift, scale):
        if (
            type(norm) is nn.LayerNorm
            and norm.weight is None
            and norm.bias is None
            and x.is_cuda
            and x.dim() == 3
            and x.dtype in half
            and shift.dtype == x.dtype
            and scale.dtype == x.dtype
            and shift.dim() == 3
            and scale.dim() == 3
            and x.stride(-1) == 1
            and shift.stride(-1) == 1
            and scale.stride(-1) == 1
            and tuple(norm.normalized_shape) == (x.shape[-1],)
        ):
            from examples.SimWAM_NAVSIM.aiter_fusions import layernorm_modulate

            out = layernorm_modulate(x, shift, scale, norm.eps)
            if out is not None:
                stats["fused"] += 1
                return out
        stats["fallback"] += 1
        return mot.modulate(norm(x), shift, scale)

    def build_expert_attention_io(self, expert, block, x, freqs, t_mod):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self._split_modulation(block, t_mod)
        )
        attn_input = ln_mod(block.norm1, x, shift_msa, scale_msa)
        q = block.self_attn.norm_q(block.self_attn.q(attn_input))
        k = block.self_attn.norm_k(block.self_attn.k(attn_input))
        v = block.self_attn.v(attn_input)
        q = mot.rope_apply(q, freqs, block.num_heads)
        k = mot.rope_apply(k, freqs, block.num_heads)
        use_gradient_checkpointing = bool(
            getattr(expert, "use_gradient_checkpointing", False)
        )
        return (
            q,
            k,
            v,
            x,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
            use_gradient_checkpointing,
        )

    def apply_expert_post_block(
        block,
        residual_x,
        mixed_attn_out,
        gate_msa,
        shift_mlp,
        scale_mlp,
        gate_mlp,
        context_payload,
    ):
        x = block.gate(residual_x, gate_msa, block.self_attn.o(mixed_attn_out))
        if context_payload is not None:
            context = context_payload.get("context")
            if context is not None:
                context_mask = context_payload.get("mask")
                if context_mask is not None and context_mask.dim() == 3:
                    context_mask = context_mask.unsqueeze(1)
                x = x + block.cross_attn(block.norm3(x), context, ctx_mask=context_mask)
        mlp_input = ln_mod(block.norm2, x, shift_mlp, scale_mlp)
        return block.gate(x, gate_mlp, block.ffn(mlp_input))

    build_expert_attention_io._ln_mod = True
    _STATS["ln_modulate"] = stats
    mot.MoT._build_expert_attention_io = build_expert_attention_io
    mot.MoT._apply_expert_post_block = staticmethod(apply_expert_post_block)
    logger.info("DiT blocks run LayerNorm + modulate as one AITER kernel")


def install_exact_gate() -> None:
    """``GateModule`` (``x + gate * residual``) in one Triton kernel that rounds like torch's two ops.

    The kernel computes in fp32 and rounds the product to its dtype before the add, without a fused multiply-add,
    so the output is bit-identical to the original multiply and add; its backward runs the same ops autograd
    runs for them (AITER's ``fused_indexed_gated_residual`` with ``round_intermediate``, through
    ``aiter_fusions.gate_residual``; bf16 operands only). One launch instead of two in every block, rollout and
    training alike, and no change to the backward. Calls that are not 3-D with a dense last dimension keep
    the original; with ``SIMWAM_GRPO_FUSED_MODULATE=1`` that patch is used instead. ``SIMWAM_GRPO_EXACT_GATE=0``
    turns it off.
    """
    if not _switch("SIMWAM_GRPO_EXACT_GATE", "1"):
        return
    import simwam.models.wan22.wan_video_dit as wvd
    import torch

    if getattr(wvd.GateModule.forward, "_exact", False):
        return
    previous = wvd.GateModule.forward
    dtypes = {torch.bfloat16, torch.float32}
    stats = {"fused": 0, "fallback": 0}

    def gate_forward(self, x, gate, residual):
        if (
            _RT["SIMWAM_GRPO_EXACT_GATE"]
            and not _RT.get("SIMWAM_GRPO_FUSED_MODULATE")
            and x.is_cuda
            and x.dim() == gate.dim() == residual.dim() == 3
            and x.is_contiguous()
            and gate.stride(-1) == residual.stride(-1) == 1
            and torch.broadcast_shapes(x.shape, gate.shape, residual.shape) == x.shape
            and {x.dtype, gate.dtype, residual.dtype} <= dtypes
        ):
            from examples.SimWAM_NAVSIM.aiter_fusions import gate_residual

            out = gate_residual(x, gate, residual)
            if out is not None:
                stats["fused"] += 1
                return out
        stats["fallback"] += 1
        return previous(self, x, gate, residual)

    gate_forward._exact = True
    _STATS["exact_gate"] = stats
    wvd.GateModule.forward = gate_forward
    logger.info(
        "GateModule runs x + gate * residual in one AITER kernel, bit-identical"
    )


def install_aiter_layernorm() -> None:
    """``nn.LayerNorm`` with affine weights on aiter's Triton ``layer_norm`` (forward and backward).

    In the DiT blocks this is the cross-attention input norm (``norm3``; the other two norms have no weights and
    are fused with the modulation by ``install_fused_ln_modulate``). Rollout and training both take aiter's
    kernel, so they still agree with each other; it is not bit-identical to torch's LayerNorm. Calls that are
    not bf16 on the GPU with weight and bias over the last dimension keep torch's. ``SIMWAM_GRPO_AITER_LAYERNORM=0``
    turns it off.
    """
    if not _switch("SIMWAM_GRPO_AITER_LAYERNORM", "1"):
        return
    import torch
    from torch import nn

    if getattr(nn.LayerNorm.forward, "_aiter", False):
        return
    previous = nn.LayerNorm.forward
    state = {"fn": None}
    stats = {"aiter": 0, "torch": 0}

    def forward(self, x):
        w, b = self.weight, self.bias
        if (
            w is not None
            and b is not None
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and w.dtype == x.dtype
            and b.dtype == x.dtype
            and len(self.normalized_shape) == 1
            and x.shape[-1] == w.shape[0]
        ):
            if state["fn"] is None:
                from aiter.ops.triton.normalization.norm import layer_norm

                state["fn"] = layer_norm
            stats["aiter"] += 1
            n = x.shape[-1]
            return state["fn"](x.reshape(-1, n), w, b, self.eps).view(x.shape)
        stats["torch"] += 1
        return previous(self, x)

    forward._aiter = True
    _STATS["aiter_layernorm"] = stats
    nn.LayerNorm.forward = forward
    logger.info("nn.LayerNorm with weights runs aiter's Triton layer_norm")


def install_overlap_reward_logprobs() -> None:
    """Score PDM rewards in the worker pool while the rollout's log-probs run on the GPU.

    ``_rollout`` scores the trajectories and only then computes the old log-probs, which do
    not depend on the rewards. With the pool from ``install_parallel_pdm_reward`` the
    rewards are submitted asynchronously right after sampling; the old log-probs and the
    reference log-probs of the first inner epoch (stored where ``install_ref_logprob_cache``
    looks) are computed while the workers simulate, and the rewards are collected before the
    advantages. Everything else follows ``SimWAMGRPOTrainer._rollout``.
    Needs both of those patches; ``SIMWAM_GRPO_OVERLAP_REWARD=0`` turns it off. The next batch's metric caches are
    loaded into the workers while the current batch trains (``SIMWAM_GRPO_PDM_PREFETCH=1``, the default);
    ``rollout`` loads the batch's own when its rollout starts and ``0`` turns prefetching off.
    """
    if os.environ.get("SIMWAM_GRPO_OVERLAP_REWARD", "1").strip().lower() in _OFF:
        return
    import time

    import torch
    from simwam.datasets.navsim.pdm_reward import _SUBMETRIC_COLUMNS, NavSimPDMReward
    from simwam.trainer_grpo import SimWAMGRPOTrainer

    if getattr(SimWAMGRPOTrainer._rollout, "_overlap", False):
        return
    if not getattr(NavSimPDMReward.score_batch, "_parallel", False):
        logger.warning(
            "install_overlap_reward_logprobs needs install_parallel_pdm_reward; skipped"
        )
        return
    rollout_orig = SimWAMGRPOTrainer._rollout
    workers = int(os.environ.get("SIMWAM_GRPO_PDM_WORKERS", "8") or 8)
    prefetch = os.environ.get("SIMWAM_GRPO_PDM_PREFETCH", "1").strip().lower()
    _switch("SIMWAM_GRPO_PDM_PREFETCH", "1")
    if prefetch == "rollout":
        # the current batch's metric caches are loaded into the workers when the rollout starts, queued ahead of the
        # scoring that needs them. Every worker loads every token of the batch, and the VAE, condition and denoising
        # (~140 ms on MI350X) are not enough to hide that: in a 4-card run the scoring then waited ~250 ms more per
        # rollout than with "1"
        _PDM_PREFETCH["on"] = True
        next_orig = SimWAMGRPOTrainer._next_batch

        def _next_batch(self):
            batch = next_orig(self)
            reward = self.action_reward
            if hasattr(reward, "_pool_init_args"):
                pool = _pdm_pool(reward, workers)
                _PDM_PREFETCH["warm"] = [
                    pool.map_async(
                        _pdm_worker_warm, [token] * reward._pool_workers, chunksize=1
                    )
                    for token in dict.fromkeys(batch["token"])
                ]
                _PDM_PREFETCH["warm_t"] = time.time()
                pdm = _STATS.setdefault("pdm", {"rollouts": 0})
                pdm["prefetched"] = pdm.get("prefetched", 0) + 1
            return batch

        SimWAMGRPOTrainer._next_batch = _next_batch
    elif prefetch not in _OFF:
        # A few tokens' metric caches take 0.3-0.6 s to load (lzma + unpickle, in all workers at once), and the
        # rollout then waits for them (the other rank too). The batch after the current one is fetched one call
        # early, its token's cache is loaded into every worker while the current batch trains (see collect), and
        # the epoch / batch counters are kept as if it had not been fetched yet.
        _PDM_PREFETCH["on"] = True
        next_orig = SimWAMGRPOTrainer._next_batch

        def _next_batch(self):
            ahead = self.__dict__.pop("_pdm_ahead", None)
            if ahead is None:
                batch = next_orig(self)
            else:
                batch, counters = ahead
                self.epoch, self.batch_in_epoch = counters
            counters = (self.epoch, self.batch_in_epoch)
            nxt = next_orig(self)
            self._pdm_ahead = (nxt, (self.epoch, self.batch_in_epoch))
            self.epoch, self.batch_in_epoch = counters
            _PDM_PREFETCH["tokens"] = list(nxt["token"])
            return batch

        SimWAMGRPOTrainer._next_batch = _next_batch

    def submit(reward, abs_poses, tokens, device):
        pool = _pdm_pool(reward, workers)
        poses_np = abs_poses.detach().to(device="cpu", dtype=torch.float32).numpy()
        _PDM_PREFETCH["submit_t"] = time.time()
        return pool.map_async(
            _pdm_worker_score, [(t, poses_np[i]) for i, t in enumerate(tokens)]
        )

    def collect(reward, pending, tokens, device):
        t_wait = time.perf_counter()
        results = pending.get()
        t_wait = time.perf_counter() - t_wait
        pdm = _STATS.setdefault("pdm", {"rollouts": 0})
        # the last rollout's wait here, how long its scoring queued behind other pool tasks, and its metric-cache
        # load and PDM simulation times per trajectory (worker side)
        pdm["collect_wait_ms"] = round(1000 * t_wait, 1)
        starts = [res[5] for res in results if res[0] == "ok" and len(res) > 5]
        if starts and _PDM_PREFETCH.get("submit_t"):
            pdm["score_queue_ms"] = round(
                1000 * (min(starts) - _PDM_PREFETCH["submit_t"]), 1
            )
        times = [res[4] for res in results if res[0] == "ok" and len(res) > 4]
        if times:
            pdm["rollouts"] += 1
            pdm["load_max_ms"] = round(1000 * max(t[0] for t in times), 1)
            pdm["load_sum_ms"] = round(1000 * sum(t[0] for t in times), 1)
            pdm["sim_max_ms"] = round(1000 * max(t[1] for t in times), 1)
            pdm["sim_sum_ms"] = round(1000 * sum(t[1] for t in times), 1)
        # the prefetch tasks that loaded this batch's metric caches: load and barrier times, broken barriers, and
        # when the last of them finished relative to the submission of the scoring (negative: before it)
        warm = _PDM_PREFETCH.pop("warm", None)
        if warm:
            done = [w for ar in warm if ar.ready() for w in ar.get()]
            pdm["warm_pending"] = sum(not ar.ready() for ar in warm)
            if done:
                pdm["warm_load_max_ms"] = round(1000 * max(w[0] for w in done), 1)
                pdm["warm_load_sum_ms"] = round(1000 * sum(w[0] for w in done), 1)
                pdm["warm_barrier_max_ms"] = round(1000 * max(w[1] for w in done), 1)
                pdm["warm_broken"] = sum(bool(w[2]) for w in done)
                if _PDM_PREFETCH.get("submit_t"):
                    pdm["warm_end_vs_submit_ms"] = round(
                        1000 * (max(w[3] for w in done) - _PDM_PREFETCH["submit_t"]), 1
                    )
                if _PDM_PREFETCH.get("warm_t"):
                    pdm["warm_span_ms"] = round(
                        1000 * (max(w[3] for w in done) - _PDM_PREFETCH["warm_t"]), 1
                    )
        nxt = _PDM_PREFETCH["tokens"]
        if _PDM_PREFETCH["on"] and nxt:
            # the pool is idle until the next rollout scores: load the next batch's metric caches now
            _PDM_PREFETCH["tokens"] = None
            pool = _pdm_pool(reward, workers)
            _PDM_PREFETCH["warm"] = [
                pool.map_async(
                    _pdm_worker_warm, [token] * reward._pool_workers, chunksize=1
                )
                for token in dict.fromkeys(nxt)
            ]
            _PDM_PREFETCH["warm_t"] = time.time()
            pdm["prefetched"] = pdm.get("prefetched", 0) + 1
        reward.last_num_total = len(tokens)
        reward.last_num_missing = 0
        reward.last_num_failed = 0
        reward._true_pdms, reward._submetric_rows = [], []
        nan_row = {name: float("nan") for name in _SUBMETRIC_COLUMNS}
        rewards = []
        for token, res in zip(tokens, results):
            if res[0] == "ok":
                reward._true_pdms.append(res[2])
                reward._submetric_rows.append(res[3])
                rewards.append(res[1])
                continue
            if res[0] == "missing":
                reward.last_num_missing += 1
            else:
                reward.last_num_failed += 1
                logger.warning("PDM scoring failed for token %s: %s", token, res[1])
            rewards.append(reward.failure_reward)
            reward._submetric_rows.append(dict(nan_row))
        return torch.tensor(rewards, device=device, dtype=torch.float32)

    @torch.no_grad()
    def _rollout(self, model, batch):
        reward = self.action_reward
        if (
            not isinstance(reward, NavSimPDMReward)
            or not hasattr(reward, "_pool_init_args")
            or not self.ppo_enabled
            or self.kl_gate_enabled
        ):
            return rollout_orig(self, model, batch)
        input_image, action_horizon, context, context_mask, proprio, tokens = (
            self._batch_condition_inputs(batch)
        )
        cond_b = model.build_action_condition(
            input_image, action_horizon, context, context_mask, proprio
        )
        cond_bg = model.expand_condition(cond_b, self.group_size)
        chain, timesteps, deltas, stoch_idx = model.sample_action_chain(
            cond_bg, action_horizon, deterministic=False
        )
        abs_poses = self.train_dataset.denormalize_action(chain[:, -1])
        tokens_bg = [tok for tok in tokens for _ in range(self.group_size)]
        pending = submit(reward, abs_poses, tokens_bg, self.accelerator.device)
        il_abs = None
        steps_ahead = max(self.num_inner_epochs * self.rollout_buffer_batches, 1)
        will_visualize = (
            self.vis_enabled
            and self.accelerator.is_main_process
            and self.vis_every > 0
            and any(
                (self.global_step + 1 + j) % self.vis_every == 0
                for j in range(steps_ahead)
            )
        )
        if will_visualize:
            det_chain, _, _, _ = model.sample_action_chain(
                cond_b, action_horizon, deterministic=True
            )
            il_abs = self.train_dataset.denormalize_action(det_chain[:, -1])
        old_logp = model.action_chain_logprobs(
            cond_bg, chain, timesteps, deltas, stoch_idx=stoch_idx
        ).detach()
        ref = model.action_chain_logprobs(
            cond_bg,
            chain,
            timesteps,
            deltas,
            stoch_idx=stoch_idx,
            use_ref=True,
            return_terms=True,
        )
        rewards = collect(reward, pending, tokens_bg, self.accelerator.device)
        pdm_fail_frac = float(getattr(reward, "last_fail_frac", 0.0))
        true_pdms = float(getattr(reward, "last_true_pdms", float("nan")))
        reward_submetrics = getattr(reward, "last_submetrics", None)
        bsz = len(tokens)
        rewards_mat = rewards.view(bsz, self.group_size)
        advantage_info = self._compute_advantages(rewards_mat)
        num_unavailable = int(sum(0 if reward.available(t) else 1 for t in tokens))
        return {
            "cond_b": cond_b,
            "cond_bg": cond_bg,
            "chain": chain,
            "timesteps": timesteps,
            "deltas": deltas,
            "stoch_idx": stoch_idx,
            "num_sde_steps": int(stoch_idx.numel()),
            "pdm_fail_frac": pdm_fail_frac,
            "true_pdms": true_pdms,
            "reward_submetrics": reward_submetrics,
            "rewards": rewards.detach(),
            **advantage_info,
            "num_unavailable": num_unavailable,
            "tokens": tokens,
            "abs_group": abs_poses.reshape(
                bsz, self.group_size, abs_poses.shape[1], abs_poses.shape[2]
            ),
            "il_abs": il_abs,
            "old_logp": old_logp,
            "old_mean": None,
            "old_std": None,
            "_ref_logprobs": ref,
        }

    _rollout._overlap = True
    SimWAMGRPOTrainer._rollout = _rollout
    logger.info(
        "PDM rewards are scored while the rollout's old/reference log-probs run"
    )


def enable_lumen(model, spec: str):
    """Apply ``LumenConfig.enable`` once per requested patch."""
    requested = []
    for key in str(spec).split(","):
        key = key.strip()
        if not key or key.lower() in _OFF:
            continue
        requested.append(key)
    if not requested:
        return model

    applied = []
    for key in requested:
        if key == "lumen_linear":
            # LumenConfig binds its GEMM on each nn.Linear instance, which bypasses the
            # per-step GEMM split of install_batched_logprobs, and LoRA A/B have no route.
            logger.warning("lumen_linear is not supported by this example; ignored")
            continue
        if key not in _PATCHES:
            logger.warning("Unknown LUMEN_ENABLE flag %r; ignored", key)
            continue
        from atomrl.lumen.config import LumenConfig

        try:
            _, model = LumenConfig(scaling="none", **{key: True}).enable(model)
            applied.append(key)
        except Exception as exc:  # noqa: BLE001 - one flag failing keeps the others
            logger.warning("%s failed (%s); that op stays on torch", key, exc)
    if "aiter_conv" in applied:
        from torch import nn

        convs = [m for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Conv3d))]
        bound = [m for m in convs if getattr(m._conv_forward, "_lumen_conv", False)]
        n3 = sum(isinstance(m, nn.Conv3d) for m in bound)
        logger.info(
            "aiter_conv bound %d Conv3d and %d Conv2d of %d convolutions",
            n3,
            len(bound) - n3,
            len(convs),
        )
        if n3 == 0 and any(isinstance(m, nn.Conv3d) for m in convs):
            logger.warning(
                "aiter_conv is on but no Conv3d is bound; every Conv3d stays on torch"
            )
    _log_coverage(model)
    logger.info("Lumen enabled on SimWAM: %s", applied)
    return model
