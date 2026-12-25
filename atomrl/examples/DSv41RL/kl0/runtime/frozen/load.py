# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The training side's log-prob forward runs its routed experts as ATOM does, through aiter's FlyDSL MoE on the
release checkpoint's FP4 bytes with MXFP8 activations (the same kernels and quantization as ATOM's rollout MoE):
the EP group all-gathers the layer's input and routing, each rank runs its 48 experts under an expert mask on the
global top-6 ids, and the partial sums are all-reduced; the shared expert stays the training side's. Only the
log-prob forward (`ops.forward_only`, grad off) changes; the routing is the release gate's (sqrtsoftplus, top-6 of
score + bias sorted by score, renormalized, times the route scale), from Megatron's router logits. The KL=0 path
uses the expert loading here (_Experts, _expert_weights; expert_cache.py, stage_packed.py); install() patches a
model on its own:

    from frozen import load; load.install(model_dir)"""

import collections
import json
import os

import torch
import torch.distributed as dist
import torch.nn.functional as F

COUNTS: collections.Counter = collections.Counter()


class _Experts:
    """What ATOM's `fused_moe_deterministic` reads off its experts object."""

    def __init__(self, w13, s13, w2, s2, n_global):
        self.w13_weight, self.w13_weight_scale = w13, s13
        self.w2_weight, self.w2_weight_scale = w2, s2
        self.global_num_experts = n_global


def _expert_weights(get, layer: int, experts) -> tuple:
    from aiter import dtypes
    from aiter.ops.shuffle import moe_shuffle_scale, moe_shuffle_weight

    p = [f"layers.{layer}.ffn.experts.{e}." for e in experts]

    def u8(name):
        return get(name).view(torch.uint8)

    w13 = torch.stack(
        [torch.cat([u8(q + "w1.weight"), u8(q + "w3.weight")]) for q in p]
    ).cuda()
    s13 = torch.stack(
        [torch.cat([u8(q + "w1.scale"), u8(q + "w3.scale")]) for q in p]
    ).cuda()
    w2 = torch.stack([u8(q + "w2.weight") for q in p]).cuda()
    s2 = torch.stack([u8(q + "w2.scale") for q in p]).cuda()
    n = len(p)
    w13 = moe_shuffle_weight(
        w13.view(dtypes.fp4x2), experts_cnt=n, is_guinterleave=True, gate_up=True
    )
    w2 = moe_shuffle_weight(
        w2.view(dtypes.fp4x2), experts_cnt=n, is_guinterleave=True, gate_up=False
    )
    s13 = moe_shuffle_scale(
        s13.reshape(-1, s13.shape[-1]), n, is_guinterleave=True, gate_up=True
    )
    s2 = moe_shuffle_scale(
        s2.reshape(-1, s2.shape[-1]), n, is_guinterleave=True, gate_up=False
    )
    return w13, s13, w2, s2


def install(model_dir: str) -> None:
    # import order kept as in the measured runs (I001)
    from safetensors import safe_open  # noqa: I001

    from atomrl.models.deepseek_v41 import megatron_moe, ops

    # one-shot open, closed as the expression ends (SIM115)
    wmap = json.load(
        open(os.path.join(model_dir, "model.safetensors.index.json"))  # noqa: SIM115
    )["weight_map"]

    def get(name):
        with safe_open(os.path.join(model_dir, wmap[name]), "pt", device="cpu") as f:
            return f.get_tensor(name)

    cache: dict[int, _Experts] = {}
    plain = megatron_moe.MegatronMoE.forward

    def forward(self, x, routes=None):
        if routes is not None or not (
            ops._FORWARD_ONLY and not torch.is_grad_enabled()
        ):
            return plain(self, x, routes)
        # import order kept as in the measured runs (I001)
        from aiter.ops.flydsl.moe_common import (  # noqa: I001
            # import kept as in the measured runs (F401)
            GateMode,  # noqa: F401
        )
        from atom.model_ops.routed_expert_lora import fused_moe_deterministic
        from megatron.core import parallel_state as mpu

        COUNTS["atom moe"] += 1
        layer = self.layer_number - 1
        ep, rank = (
            mpu.get_expert_model_parallel_world_size(),
            mpu.get_expert_model_parallel_rank(),
        )
        group = mpu.get_expert_model_parallel_group()
        n_local, n_global = self.n_local, self.n_local * ep
        if layer not in cache:
            w = _expert_weights(get, layer, range(n_local * rank, n_local * (rank + 1)))
            cache[layer] = _Experts(*w, n_global)
        b, s, d = x.shape
        x2 = x.reshape(-1, d).contiguous()
        router = self.layer.router
        logits = router.gating(x2).float()
        scores = F.softplus(logits).sqrt()
        k = router.config.moe_router_topk
        ids = torch.topk(
            scores + router.expert_bias.float(), k, dim=-1, sorted=True
        ).indices
        weights = scores.gather(1, ids)
        weights = (
            weights
            / (weights.sum(-1, keepdim=True) + 1e-20)
            * float(router.config.moe_router_topk_scaling_factor)
        )
        n = torch.tensor([x2.shape[0]], device=x2.device)
        sizes = [torch.zeros_like(n) for _ in range(ep)]
        dist.all_gather(sizes, n, group=group)
        sizes = [int(t) for t in sizes]
        top = max(sizes)

        def gather(t):
            pad = t.new_zeros((top - t.shape[0], *t.shape[1:]))
            parts = [torch.empty_like(torch.cat([t, pad])) for _ in range(ep)]
            dist.all_gather(parts, torch.cat([t, pad]).contiguous(), group=group)
            return torch.cat([q[:m] for q, m in zip(parts, sizes)])

        xs, ids_all, w_all = gather(x2), gather(ids.to(torch.int32)), gather(weights)
        mask = torch.zeros(n_global + 1, dtype=torch.int32, device=x2.device)
        mask[n_local * rank : n_local * (rank + 1)] = 1
        part = fused_moe_deterministic(
            cache[layer],
            xs,
            w_all,
            ids_all,
            expert_mask=mask,
            num_local_tokens=None,
            swiglu_limit=10.0,
            interleaved=True,
        )
        dist.all_reduce(part, group=group)
        start = sum(sizes[:rank])
        routed = part[start : start + sizes[rank]].view(b, s, d)
        shared = self.layer.shared_experts(x.transpose(0, 1).contiguous())
        shared = shared[0] if isinstance(shared, tuple) else shared
        return (routed + shared.transpose(0, 1)).to(x.dtype)

    megatron_moe.MegatronMoE.forward = forward
