# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Replicate the four native FP8 shared-expert partitions on frozen layer 0."""

# import kept as in the measured runs; import order kept as in the measured runs (F401, I001)
from pathlib import Path  # noqa: F401, I001
import torch

# import kept as in the measured runs (F401)
from safetensors import safe_open  # noqa: F401
from aiter.ops.shuffle import shuffle_weight

# import kept as in the measured runs (F401)
from atom.model_ops.blockscale import native_quant_linear, quantize_fp8  # noqa: F401
from atom.models.deepseek_v4 import (
    Expert,
    silu_and_mul_mxfp8_available,
    silu_and_mul_mxfp8_fuse,
    aiter_silu_and_mul,
    QuantType,
)


def prepare_shared(read, layer=0):
    prefix = f"layers.{layer}.ffn.shared_experts."

    def split(names, dim):
        def load(name):
            vals = [read(prefix + w + "." + name).cuda() for w in names]
            return [
                torch.cat([x.view(torch.uint8) for x in shards], 0).view(vals[0].dtype)
                for shards in zip(*(v.chunk(4, dim) for v in vals))
            ]

        return [
            (shuffle_weight(w.contiguous(), layout=(16, 16)), s.contiguous())
            for w, s in zip(load("weight"), load("scale"))
        ]

    return list(zip(split(("w1", "w3"), 0), split(("w2",), 1)))


def mm(x, weights, scale=None):
    w, s = weights
    return native_quant_linear(
        x,
        w,
        s,
        x_scale=scale,
        weight_group_rows=32,
        weight_preshuffled=True,
        dtype=torch.bfloat16,
    )


class Projection:
    native_a8_group_rows = 32
    runs_bf16 = False
    quant_type = QuantType.per_1x128

    def __init__(self, weights):
        self.weight, self.scale = weights

    def __call__(self, x, x_scale=None):
        return mm(x, (self.weight, self.scale), x_scale)


class Native:
    use_fused_clamp_act_mul = False  # 576 columns at TP4
    swiglu_limit = 10.0
    w2_takes_silu_and_mul_mxfp8 = Expert.w2_takes_silu_and_mul_mxfp8
    reads_mxfp8_input = Expert.reads_mxfp8_input
    __call__ = Expert.forward

    def __init__(self, pair):
        self.gate_up_proj, self.w2 = map(Projection, pair)


def shared_part(x, pair):
    up, down = pair
    z = mm(x, up)
    if silu_and_mul_mxfp8_available():
        act, scale = silu_and_mul_mxfp8_fuse(z, 10.0)
        return mm(act, down, scale)
    a = z.new_empty((len(x), 576))
    aiter_silu_and_mul(a, z, 10.0)
    return mm(a, down)
