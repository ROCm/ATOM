# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Runtime patches for SimWAM NAVSIM FlowGRPO: Lumen kernels and a faster training loop.

SimWAM is not modified. Every patch has an entry in the ``LUMEN_PATCH`` list, read
through ``options.py``; README.md describes each one. Manual data parallel and the training
CUDA graphs live in ``manual_dp.py`` and ``train_graphs.py``.
"""

from __future__ import annotations

import logging

from examples.SimWAM_NAVSIM import options

logger = logging.getLogger(__name__)

# counters of the verify modes, by patch
_STATS = {}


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
        kwargs = options.lumen_kwargs()
        if kwargs:
            enable_lumen(self, kwargs)

    configure_grpo._lumen_hook = True
    ActionGRPOMixin.configure_grpo = configure_grpo


def install_lora_init_seed(seed: int) -> None:
    """Seed every RNG (plus rank) with ``seed`` (the config's) right before ``configure_grpo`` draws LoRA A.

    On the NAVSIM path SimWAM seeds only in the trainer, after LoRA A is drawn, so two runs of the
    same config start from different adapters. The trainer re-seeds later as before, so rollout
    noise is unchanged. ``lora_seed``.
    """
    if not options.on("lora_seed"):
        return
    from simwam.models.wan22.simwam_grpo import ActionGRPOMixin
    from simwam.utils.pytorch_utils import set_global_seed

    if getattr(ActionGRPOMixin.configure_grpo, "_lora_seed", False):
        return
    seed = int(seed)
    original = ActionGRPOMixin.configure_grpo

    def configure_grpo(self, grpo_cfg):
        set_global_seed(seed)
        original(self, grpo_cfg)

    configure_grpo._lora_seed = True
    ActionGRPOMixin.configure_grpo = configure_grpo
    logger.info("RNGs are seeded with %d (+rank) before LoRA initialisation", seed)


def install_ref_logprob_cache() -> None:
    """Score each rollout with the frozen reference expert once, not once per inner epoch.

    Every inner epoch calls ``action_chain_logprobs(..., use_ref=True)`` on the same rollout with
    the frozen expert; the first result is kept on the rollout dict. ``ref_cache``.
    """
    if not options.on("ref_cache"):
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
        # the cache holds the (logp, terms) of a return_terms=True call, which is how _policy_loss and the
        # overlapped rollout make it; a call without terms gets the logp, and computes it if nothing is cached
        cached = rollout.get("_ref_logprobs")
        if not kwargs.get("return_terms"):
            return cached[0] if cached is not None else logprobs(self, *args, **kwargs)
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
    """One capturable Triton launch for ``hf_attn_patch``'s masked no-grad attention (``lean_attn``).

    ``hf_attn_patch`` copies unit scales from the host, which falls back to torch SDPA under capture.
    Inside ``action_velocity`` the masks are all True (checked per condition, outside capture), so a
    resident zero bias broadcast over the batch gives one launch for all samples; other calls go to
    ``hf_attn_patch`` and are never captured. With ``dit_sdpa_efficient=aiter_backward`` those calls drop their masks
    before they reach it, so only the graphs' mask flag is kept and no wrapper is installed.
    """
    if not options.on("lean_attn"):
        return
    if options.listed(options.AITER_BACKWARD):
        _STATS["lean_attn"] = {"lean": 0}

        def flag(cond, action_len):
            from atomrl.lumen.ops.attention import hf_patch

            if hf_patch._original_sdpa is None:
                return None
            return _masks_all_true(cond, action_len)

        _LEAN_ATTN["flag"] = flag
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

    verify = options.on("verify")
    stats = {"lean": 0, "mismatch": 0, "max_diff": 0.0}
    inner = {"sdpa": None, "ones": {}, "zeros": {}}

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
            not _LEAN_ATTN["on"]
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
            sdpa._simwam_lean_inner = inner["sdpa"]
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
        _LEAN_ATTN["on"] = _masks_all_true(cond, int(latents_action.shape[1]))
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
    _LEAN_ATTN["flag"] = lambda cond, action_len: (
        _masks_all_true(cond, action_len) if inner["sdpa"] is not None else None
    )


# the prefill graph's mask flag, read by install_drop_true_masks while it captures
_DROP = {}


def _masks_all_true(cond, action_len=None) -> bool:
    """Whether the action rows of the MoT mask and the context mask are all True (cached on ``cond``)."""
    horizon = int(cond["action_horizon"])
    al = horizon if action_len is None else int(action_len)
    key = "_masks_all_true" if al == horizon else f"_masks_all_true_{al}"
    flag = cond.get(key)
    if flag is None:
        vs = int(cond["video_seq_len"])
        flag = bool(cond["attention_mask"][vs : vs + al, : vs + al].all()) and bool(
            cond["context_mask"].all()
        )
        cond[key] = flag
    return flag


def _prefill_masks_all_true(video_context_payload, video_attention_mask) -> bool:
    ctx = (video_context_payload or {}).get("mask")
    return bool(video_attention_mask.all()) and (ctx is None or bool(ctx.all()))


def install_drop_true_masks() -> None:
    """With ``dit_sdpa_efficient=aiter_backward``: SimWAM's attention entry without the masks declared all True
    (``attention.py``), so the DiT SDPA route takes those calls, and the declarations.

    The action expert's and the video prefill's masks are all True here; they are checked once per
    condition and per prefill, outside any CUDA graph, and the calls run inside
    ``attention.sdpa_masks_all_true(flag)``.
    """
    if not options.listed(options.AITER_BACKWARD):
        return
    import torch
    from simwam.models.wan22.mot import MoT
    from simwam.models.wan22.simwam_grpo import ActionGRPOMixin

    from examples.SimWAM_NAVSIM.attention import (
        install_flash_attention_entry,
        sdpa_masks_all_true,
    )

    if getattr(ActionGRPOMixin.action_velocity, "_drop_masks", False):
        return
    install_flash_attention_entry()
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
        with sdpa_masks_all_true(flag):
            return velocity(
                self, latents_action, timestep_action, cond, use_ref=use_ref
            )

    prefill = MoT.prefill_video_cache

    def prefill_video_cache(
        self,
        video_tokens,
        video_freqs,
        video_t_mod,
        video_context_payload,
        video_attention_mask,
    ):
        if torch.cuda.is_current_stream_capturing():
            # install_prefill_graph checks the masks before capturing
            flag = bool(_DROP.get("prefill_flag"))
        else:
            flag = _prefill_masks_all_true(video_context_payload, video_attention_mask)
        with sdpa_masks_all_true(flag):
            return prefill(
                self,
                video_tokens,
                video_freqs,
                video_t_mod,
                video_context_payload,
                video_attention_mask,
            )

    action_velocity._drop_masks = True
    ActionGRPOMixin.build_action_condition = build_action_condition
    ActionGRPOMixin.expand_condition = expand_condition
    ActionGRPOMixin.action_velocity = action_velocity
    MoT.prefill_video_cache = prefill_video_cache


def _freqs_to(model, device) -> None:
    """ActionDiT keeps its RoPE table as a plain CPU attribute and copies it to the device on every forward; a
    pageable host copy cannot be captured, so the experts get a device copy before a capture.
    """
    import torch

    for expert in (model.action_expert, getattr(model, "ref_action_expert", None)):
        freqs = getattr(expert, "freqs", None)
        if torch.is_tensor(freqs) and freqs.device != device:
            expert.freqs = freqs.to(device)


def _capture_nograd(run):
    """Run ``run`` twice on a side stream, then capture it into a CUDA graph; returns (graph, output)."""
    import torch

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(2):
            run()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    # These forward-only captures work on PyTorch's default capture stream. The training graphs
    # capture on their warmup stream instead because hipBLASLt failed there on a new stream
    # (train_graphs.install_train_graphs). A failed capture here runs eagerly and logs a warning
    # (_graph_for); the capture stream is part of what the graph records.
    with torch.cuda.graph(graph):
        out = run()
    return graph, out


def _graph_for(graphs, key, capture, what):
    """``graphs[key]``, captured on first use; ``False`` (run eagerly) if the capture fails."""
    g = graphs.get(key)
    if g is None:
        try:
            g = capture()
        except Exception as exc:  # noqa: BLE001 - any capture failure keeps eager
            logger.warning(
                "CUDA graph capture of %s failed (%s); using eager", what, exc
            )
            g = False
        graphs[key] = g
    return g


def install_action_velocity_graphs() -> None:
    """Replay no-grad ``action_velocity`` (rollout denoising, old and reference log-probs) from CUDA graphs.

    The action expert is launch-bound on 8 tokens per sample. One graph per (expert, shapes); a
    condition's KV cache is copied once per condition. ``kv_slot``: the per-layer ``cat`` of video
    and action K/V writes only the action rows of a static buffer (the eval keeps the plain ``cat``).
    """
    if not options.on("cuda_graph"):
        return
    import torch
    from simwam.models.wan22.simwam_grpo import ActionGRPOMixin

    if getattr(ActionGRPOMixin.action_velocity, "_cuda_graph", False):
        return
    eager = ActionGRPOMixin.action_velocity
    verify = options.on("verify")
    kv_slot = options.on("kv_slot")
    xattn_kv = options.on("xattn_kv")
    graphs = {}
    stats = {
        "replay": 0,
        "eager": 0,
        "mismatch": 0,
        "loads": 0,
        "kv_slots": 0,
        "kv_slot_cats": 0,
    }
    serial = [0]
    in_eval = [False]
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
            if hit is not None:
                full, sv = hit
                if (
                    a.dtype == b.dtype == full.dtype
                    and tuple(a.shape) == (full.shape[0], sv, *full.shape[2:])
                    and tuple(b.shape)
                    == (full.shape[0], full.shape[1] - sv, *full.shape[2:])
                ):
                    full[:, sv:].copy_(b)
                    stats["kv_slot_cats"] += 1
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
    ):
        _freqs_to(self, latents.device)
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
        if slot:
            torch.cat = slot_cat
        if xkv is not None:
            # the graph reads the per-layer context K/V from the shared buffers, refilled outside it
            expert = self.ref_action_expert if use_ref else self.action_expert
            _XKV["pre"] = {
                id(b.cross_attn): (xkv[2 * i], xkv[2 * i + 1])
                for i, b in enumerate(expert.blocks)
            }
        try:
            graph, out = _capture_nograd(
                lambda: eager(self, s_lat, s_t, s_cond, use_ref=use_ref)
            )
        finally:
            torch.cat = torch_cat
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
            if xattn_kv and _XKV["reps"] <= 1 and not _XKV.get("no_pre")
            else None
        )
        # the lean attention path bakes "masks are all True" into the graph
        lean = (
            _LEAN_ATTN["flag"](cond, int(latents_action.shape[1]))
            if _LEAN_ATTN["flag"]
            else None
        )
        slot = kv_slot and not in_eval[0]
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
        )
        if lean is False:
            # hf_attn_patch falls back to torch SDPA when a host copy fails under capture, so a
            # masked call outside the lean path would be recorded with a different kernel
            graphs.setdefault(key, False)
        g = _graph_for(
            graphs,
            key,
            lambda: capture(
                self,
                latents_action,
                timestep_action,
                cond,
                use_ref,
                tensors,
                xkv,
                slot,
            ),
            "action_velocity",
        )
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


def install_prefill_graph() -> None:
    """Replay the video prefill of ``build_action_condition`` from a CUDA graph.

    The frozen video expert's prefill runs once per condition with fixed shapes and is
    launch-bound. One graph per input signature (shapes, strides, dtypes, whether the masks are
    all True); grad-enabled calls, non-GPU inputs and failed captures run eagerly. ``prefill_graph``.
    """
    if not options.on("prefill_graph"):
        return
    import torch
    from simwam.models.wan22.mot import MoT
    from torch.utils._pytree import tree_flatten, tree_map, tree_unflatten

    if getattr(MoT.prefill_video_cache, "_graph", False):
        return
    eager = MoT.prefill_video_cache
    graphs = {}
    stats = {"replay": 0, "eager": 0, "captured": 0}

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
        # read by install_drop_true_masks while capturing; the eager warm-up calls check the masks themselves
        _DROP["prefill_flag"] = flag
        graph, out = _capture_nograd(lambda: eager(self, *args))
        stats["captured"] += 1
        return {"graph": graph, "static": static, "out": out}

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
            torch.is_grad_enabled()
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
        g = _graph_for(
            graphs, key, lambda: capture(self, leaves, spec, flag), "the video prefill"
        )
        if g is False:
            stats["eager"] += 1
            return eager(self, *args)
        for s, t in zip(g["static"], tensors):
            s.copy_(t)
        g["graph"].replay()
        stats["replay"] += 1
        return tree_map(lambda t: t.clone() if torch.is_tensor(t) else t, g["out"])

    prefill_video_cache._graph = True
    _STATS["prefill_graph"] = stats
    MoT.prefill_video_cache = prefill_video_cache
    logger.info("the video prefill replays a CUDA graph")


_CHUNK = {"sizes": None, "views": None}
# data pointers of the repeated-condition buffers that shared_kv shares between the batched
# log-prob calls; the CUDA graphs use them as their static inputs instead of keeping copies
_KV_SHARE = {"ptrs": set()}
# shared video K/V buffer address -> (static [B, Sv + Sa, D] buffer it is the leading rows of, Sv); filled by
# install_batched_logprobs with kv_slot_train, read by the training graphs' capture
_KV_TRAIN_SLOTS = {}

# > 0 while install_batched_logprobs hands a grad-enabled call back to SimWAM, which calls
# action_velocity once per step before one backward; the training graphs (one per shape) let it run eagerly
_TRAIN_GRAPH_OFF = {"depth": 0}


# train_grad_flat: the manual-DP optimizer's flat bf16 gradient buffer and id(param) -> (offset,
# numel, shape) inside it; the training graphs' backward writes the LoRA gradients there
_GRAD_FLAT = {}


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


# xattn_kv: "reps" is the number of steps a batched log-prob call stacks (its context is that many
# copies of the condition's), "pre" maps a cross-attention module to its precomputed context K/V
_XKV = {"reps": 0, "pre": {}}


def install_cross_attn_kv() -> None:
    """Compute the cross-attention K/V of the text context once instead of per step.

    Rollout denoising reads per-layer K/V computed once per condition (in buffers the CUDA graphs
    read; the eval, whose condition is ``group_size`` times larger, computes them inside its
    graphs). A batched call's context is ``W`` copies, so K/V come from the first copy. Not
    bit-identical (projections on fewer rows). ``xattn_kv``.
    """
    if not options.on("xattn_kv"):
        return
    import torch
    from simwam.models.wan22 import wan_video_dit as wvd

    if getattr(wvd.CrossAttention.forward, "_xkv", False):
        return
    original = wvd.CrossAttention.forward
    stats = {"pre": 0, "dedup": 0, "full": 0, "grouped": 0}
    # xattn_grouped: a batched no-grad call attends each of the W step groups to the one copy of the context
    # K/V instead of W repeats (same keys and values per query row, so bit-identical). Not for grad-enabled
    # calls: W attention backwards cost about what the forward saves.
    grouped = options.on("xattn_grouped")

    def forward(self, x, ctx, ctx_mask=None):
        pre = _XKV["pre"].get(id(self))
        reps = _XKV["reps"]
        if pre is not None and pre[0].shape[0] == ctx.shape[0]:
            k, v = pre
            stats["pre"] += 1
        elif (
            reps > 1
            and ctx.shape[0] % reps == 0
            and grouped
            and not torch.is_grad_enabled()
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

    While ``_CHUNK["sizes"]`` is set, ``nn.Linear`` and LoRA matmuls over that total batch run per step,
    so they keep the unbatched shapes, kernels and LoRA gradient order. ``_CHUNK["views"]`` maps
    ``id(weight)`` to per-step inputs that replace the slices (the action encoder reads ``chain[:, k]``).
    """
    import torch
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

    linear._chunked = True
    nn.Linear.forward = linear
    LoRALinear.forward = lora


def install_batched_logprobs() -> None:
    """Score all stochastic steps of a chain with one grad-enabled ``action_velocity`` call.

    The steps are stacked along the batch; GEMMs still run per step (``_install_chunked_ops``), so it
    is bit-identical. Only the rigorous-SDE, unmerged path. ``batched_gemm`` and
    ``batched_logp_nograd`` (not bit-identical) and ``shared_kv``: see README.md.
    """
    if not options.on("batched_logp"):
        return
    import math

    import torch
    from simwam.models.wan22.simwam_grpo import ActionGRPOMixin
    from torch.distributions import Normal

    if getattr(ActionGRPOMixin.action_chain_logprobs, "_batched", False):
        return
    _install_chunked_ops()
    one_gemm = options.on("batched_gemm")
    nograd = options.on("batched_logp_nograd")
    share = options.on("shared_kv")
    train_slot = share and options.on("kv_slot_train")
    xattn_kv = options.on("xattn_kv")
    shared, share_serial = {}, [0]
    stats = {
        "batched": 0,
        "batched_nograd": 0,
        "fallback": 0,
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
        if xattn_kv:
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
            if grad:
                stats["fallback"] += 1
                _TRAIN_GRAPH_OFF["depth"] += 1
            try:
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
            finally:
                if grad:
                    _TRAIN_GRAPH_OFF["depth"] -= 1
        stats["batched" if grad else "batched_nograd"] += 1
        return batched(
            self, cond, chain, timesteps, deltas, steps, use_ref, return_terms
        )

    action_chain_logprobs._batched = True
    action_chain_logprobs.original = original
    action_chain_logprobs.stats = stats
    _STATS["batched_logp"] = stats
    ActionGRPOMixin.action_chain_logprobs = action_chain_logprobs
    logger.info(
        "action_chain_logprobs runs the grad-enabled steps in one action_velocity call (per-step GEMMs: %s, "
        "no-grad calls batched=%s)",
        not one_gemm,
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
    """Load ``token``'s metric cache into this worker ahead of its scoring (pdm_prefetch); the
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


def _pdm_rewards(reward, tokens, results, device):
    """Rewards, failure counters and sub-metric rows of the workers' ``results``, as ``score_batch`` sets them."""
    import torch
    from simwam.datasets.navsim.pdm_reward import _SUBMETRIC_COLUMNS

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


def install_parallel_pdm_reward() -> None:
    """Score the trajectories of one ``score_batch`` call in a pool of spawned workers.

    Each worker holds a reward object built with the same arguments; scores, failure counters and
    sub-metrics are reassembled in order. ``pdm_workers`` (``0``: serial).
    """
    workers = options.PDM_WORKERS if options.on("pdm_workers") else 0
    if workers <= 0:
        return

    import numpy as np
    import torch
    from simwam.datasets.navsim.pdm_reward import NavSimPDMReward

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
        return _pdm_rewards(self, tokens, results, device)

    __init__._parallel = True
    score_batch._parallel = True
    score_batch.serial = serial
    NavSimPDMReward.__init__ = __init__
    NavSimPDMReward.score_batch = score_batch
    logger.info("PDM rewards are scored by %d worker processes", workers)


def install_aiter_rmsnorm() -> None:
    """SimWAM ``RMSNorm`` (width 3072) on AITER's CK ``rms_norm`` through ``rmsnorm.patch_rmsnorm_class``.

    Not bit-identical. The backward is the RMSNorm formula in fp32, or with ``triton_rmsnorm_bwd``
    AITER's Triton ``rms_norm_backward`` in one launch (needs aiter#8979). ``aiter_rmsnorm``.
    """
    if not options.on("aiter_rmsnorm"):
        return
    from simwam.models.wan22 import wan_video_dit as wvd

    from examples.SimWAM_NAVSIM.rmsnorm import patch_rmsnorm_class

    patch_rmsnorm_class(
        wvd.RMSNorm,
        widths=(3072,),
        triton_backward=options.on("triton_rmsnorm_bwd"),
    )


def install_fused_lora_add() -> None:
    """``LoRALinear`` adds the scaled adapter output with one ``torch.add(alpha=)``.

    With ``alpha / r = 2.0`` the scale is a power of two, so it rounds like SimWAM's multiply and
    add. Inside a batched call the LoRA matmuls still run per step. ``fused_lora``.
    """
    if not options.on("fused_lora"):
        return
    import torch
    from simwam.models.wan22.lora import LoRALinear

    if getattr(LoRALinear.forward, "_fused_add", False):
        return

    def forward(self, x):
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


def _rope_tables(tables, freqs, seq, keep=True):
    """fp32 cos / sin tables ``[S, 1, 1, D/2]`` of the complex RoPE table ``freqs`` for ``seq`` positions.

    Cached per (table, length); built eagerly before any capture (``keep=False`` inside one). An entry holds
    ``freqs`` itself, so its address cannot be reused by another table while the entry lives, and a hit must
    be that same tensor.
    """
    import torch

    key = (freqs.data_ptr(), tuple(freqs.shape), seq)
    hit = tables.get(key)
    if hit is not None and hit[0] is freqs:
        return hit[1:]
    fr = torch.view_as_real(freqs).float()
    cos, sin = (
        fr[..., i].unsqueeze(2).expand(seq, 1, 1, fr.shape[2]).contiguous()
        for i in (0, 1)
    )
    if keep:
        tables[key] = (freqs, cos, sin)
    return cos, sin


def install_triton_rope() -> None:
    """SimWAM's ``rope_apply`` on AITER's Triton cached-table RoPE, forward and backward.

    SimWAM rotates q and k in float64 complex arithmetic (cast, complex multiply, cast back, and
    again in the backward). The pairs are consecutive (GPT-J), so AITER's ``_rope_cached_fwd`` /
    ``_rope_cached_bwd`` do it in one fp32 launch each way on strided ``[S, B, H, D]`` views. Not
    bit-identical. Calls that are not bf16 on the GPU with a complex ``[S or 1, 1, D/2]`` table
    and a power-of-two head width keep SimWAM's function. ``triton_rope``.
    """
    if not options.on("triton_rope"):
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
        return _rope_tables(
            tables, freqs, seq, keep=not torch.cuda.is_current_stream_capturing()
        )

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
    """``modulate(norm(x), shift, scale)`` of the DiT blocks in one AITER launch each way.

    Before self-attention (``norm1``) and the FFN (``norm2``) a block runs an affine-free LayerNorm
    and three element-wise kernels, launch-bound on 8 tokens per sample. AITER's
    ``fused_layernorm_indexed_adaln`` does it in fp32 with one rounding, and its backward gives
    the input gradient (``aiter_fusions.layernorm_modulate``; needs aiter#8980). Copies of
    ``MoT._build_expert_attention_io`` and ``MoT._apply_expert_post_block`` call it; other norms
    keep the original ops. Not bit-identical. ``fused_ln_modulate``.
    """
    if not options.on("fused_ln_modulate"):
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
    """``GateModule`` (``x + gate * residual``) in one AITER launch that rounds like torch's two ops.

    AITER's ``fused_indexed_gated_residual`` with ``round_intermediate`` rounds the product before
    the add, so the output is bit-identical; the backward runs the ops autograd would
    (``aiter_fusions.gate_residual``). Calls that are not 3-D with a dense last dimension keep
    the original. ``exact_gate``.
    """
    if not options.on("exact_gate"):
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
            x.is_cuda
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


def install_overlap_reward_logprobs() -> None:
    """Score PDM rewards in the worker pool while the rollout's old and reference log-probs run.

    Otherwise follows ``SimWAMGRPOTrainer._rollout``; the reference log-probs land where
    ``install_ref_logprob_cache`` looks. Needs ``install_parallel_pdm_reward``. With ``pdm_prefetch``
    the next batch's metric caches load into the workers while the current batch trains.
    """
    if not options.on("overlap_reward"):
        return
    import time

    import torch
    from simwam.datasets.navsim.pdm_reward import NavSimPDMReward
    from simwam.trainer_grpo import SimWAMGRPOTrainer

    if getattr(SimWAMGRPOTrainer._rollout, "_overlap", False):
        return
    if not getattr(NavSimPDMReward.score_batch, "_parallel", False):
        logger.warning(
            "install_overlap_reward_logprobs needs install_parallel_pdm_reward; skipped"
        )
        return
    rollout_orig = SimWAMGRPOTrainer._rollout
    workers = options.PDM_WORKERS
    prefetch = options.on("pdm_prefetch")
    if prefetch:
        # Some metric caches take 0.3-0.6 s to load. The next batch is fetched one call early and its caches are
        # loaded into every worker while the current batch trains (see collect); the epoch / batch counters are
        # kept as if it had not been fetched yet.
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
        return _pdm_rewards(reward, tokens, results, device)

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


def enable_lumen(model, kwargs):
    """Apply the ``LumenConfig`` arguments ``kwargs`` (``options.lumen_kwargs``) with one ``LumenConfig``.

    ``LumenConfig.enable`` installs the SDPA route (``hf_attn_patch``); ``install_lean_lumen_attention``
    adds its wrapper around it later, and only without ``dit_sdpa_efficient=aiter_backward``, whose calls drop their masks
    at SimWAM's attention entry (``install_drop_true_masks``) for the DiT route.
    """
    kwargs = dict(kwargs)
    if kwargs.pop("lumen_linear", False):
        # LumenConfig binds its GEMM on each nn.Linear instance, which bypasses the per-step GEMM split of
        # install_batched_logprobs, and LoRA A/B have no route.
        logger.warning("lumen_linear is not supported by this example; ignored")
    if not kwargs:
        return model
    from atomrl.lumen.config import LumenConfig

    _, model = LumenConfig(scaling="none", **kwargs).enable(model)
    logger.info("Lumen enabled on SimWAM: %s", kwargs)
    return model
