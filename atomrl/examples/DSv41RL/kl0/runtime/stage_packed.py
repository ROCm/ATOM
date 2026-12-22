# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Opt-in single-node DSv4.1-Flash LoRA path for the actual AtomRL forward.
A checkpoint provides only frozen weights. No token logits or hidden state are
read from diagnostics. All adapted tensors are the trainable stage parameters.
"""

# import order kept as in the measured runs (I001)
import contextlib, json, os  # noqa: I001
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import torch
from torch.utils.checkpoint import checkpoint
from safetensors import safe_open
from aiter.ops.shuffle import shuffle_weight
from atomrl.models.deepseek_v41.model import window_topk_idxs
from atomrl.kl_window import Window, Attend
from atomrl.kl_mhc import FrozenSeam, NativePost
from atomrl.kl_engram import forward as engram
from atom.model_ops.blockscale import dequantize_fp8_weight, quantize_fp8
from atom.model_ops.layernorm import rmsnorm2d_fwd_

# import kept as in the measured runs (F401)
from frozen.load import _expert_weights, _Experts  # noqa: F401
import kernels_packed as kernels
from kl_projection import FrozenQKV
from kl_output_c import FrozenOutput
from kl_adapter import qkv
from kl_shared import prepare_shared, shared_part
from kl_gate import GateFunction
from kl_dual import Dual
from kl_compress import compress
from kl_fixed_bf import fixed
from ep_packed import route8

ROOT = Path(os.environ.get("KL_L0_MODEL", "/model"))


@lru_cache(None)
def files():
    return json.loads((ROOT / "model.safetensors.index.json").read_text())["weight_map"]


from expert_cache import Reload


def load(block):
    attn = block.attn
    l = attn.spec.original_layer
    adapted = l >= 20
    mo = block.ffn
    rank = mo.ep_rank
    layer = mo.layer
    if mo.n_local != 48 or mo.hosted:
        raise RuntimeError("Require EP8 without replicas")
    assert (
        hasattr(layer.experts, "lora") == adapted
        and hasattr(attn.wq_a, "lora") == adapted
    )
    device = attn.wq_a.weight.device
    with contextlib.ExitStack() as ctx:
        handles = {}

        def get(k):
            path = ROOT / files()[k]
            if path not in handles:
                handles[path] = ctx.enter_context(
                    safe_open(path, framework="pt", device="cpu")
                )
            return handles[path].get_tensor(k)

        def read(name):
            return get(f"layers.{l}." + name).to(device)

        def paired(names, split=1, dim=0):
            ws, ss = [], []
            for name in names:
                key = "attn." + name
                w, s = read(key + ".weight"), read(key + ".scale")
                module = attn
                for part in name.split("."):
                    module = getattr(module, part)
                if module.weight.requires_grad or not torch.equal(
                    dequantize_fp8_weight(w, s), module.weight
                ):
                    raise RuntimeError(f"projection weight mismatch {l} {name}")
                ws.append(w.view(torch.uint8))
                ss.append(s.view(torch.uint8))
            w = torch.cat(ws).view(torch.float8_e4m3fn)
            s = torch.cat(ss).view(torch.float8_e8m0fnu)
            return tuple(
                (shuffle_weight(a.contiguous(), layout=(16, 16)), b.contiguous())
                for a, b in zip(w.chunk(split, dim), s.chunk(split, dim))
            )

        qpack = paired(("wq_a", "wkv"))[0], paired(("wq_b",), 4)
        out = tuple(zip(paired(("wo_a",), 4), paired(("wo_b",), 4, 1)))
        if adapted:
            out = tuple(
                (w.view(2, 1024, 4096), s.view(2, 32, 128), a, b)
                for (w, s), (a, b) in out
            )
        index = None
        if attn.indexer is not None:
            index = SimpleNamespace(
                qb=paired(("indexer.wq_b",))[0],
                norm=(attn.q_norm.weight, attn.kv_norm.weight),
                wg=attn.indexer.weights_proj.weight,
            )
        gate = read("ffn.gate.weight").bfloat16()
        bias = read("ffn.gate.bias").float()
        if not torch.equal(layer.router.weight.bfloat16(), gate):
            raise RuntimeError(f"router weight mismatch {l}")
        if not torch.equal(layer.router.expert_bias.float(), bias):
            raise RuntimeError(f"router bias mismatch {l}")
        shared = prepare_shared(get, l)
        idx = range(rank * 48, rank * 48 + 48)
        local = _expert_weights(get, l, idx)
        mask = torch.zeros(385, dtype=torch.int32, device=device)
        mask[idx.start : idx.stop] = 1
    return SimpleNamespace(
        q=qpack,
        out=out,
        idx=index,
        g=gate,
        b=bias,
        shared=shared,
        expert=Reload(local, mask),
    )


@lru_cache(None)
def table(dim, orig, theta, factor, bf, bs, device):
    with torch.device(device):
        return kernels.RotaryEmbedding(
            dim,
            4096,
            base=theta,
            original_length=orig,
            factor=factor,
            beta_fast=bf,
            beta_slow=bs,
        )


@torch.no_grad()
def index_select(h, z, latent, a, w, rope, cfg, ratio):
    n = len(h)
    pos = torch.arange(n, device=h.device, dtype=torch.long)
    q, s, _ = kernels.fused_dual_rmsnorm_mxfp8_quant(
        *z.split((1280, 512), -1),
        *w.norm,
        cfg.norm_eps,
        eps_k=cfg.norm_eps,
        amax_floor=kernels.AMAX_FLOOR_VALUE,
    )
    qry = rope(kernels.gemm(q, s, w.qb).view(1, -1, 32, 128), pos)[0]
    key = fixed(latent, a.indexer.wk.weight, torch.bfloat16)
    key = rmsnorm2d_fwd_(key, a.indexer.k_norm.weight, cfg.norm_eps, 128)
    key = rope(key[None], pos[: len(key) * ratio : ratio].contiguous())[0]
    weights = fixed(h, w.wg, torch.bfloat16)
    return kernels.paged(qry, key, weights, ratio, cfg)


def attend(block, cfg, cache, h, context):
    attn = block.attn
    layer = attn.spec.original_layer
    # ATOM-style projections process all tokens of the microbatch together.
    # RoPE, KV history, compression, and sparse indices are local to a row.
    batch, n, d = h.shape
    assert d == 5120 and 2 <= n <= 4096
    x = h.reshape(-1, d)
    rope = table(*attn._rope, h.device)
    if layer < 20:
        qa, kv = FrozenQKV.apply(h, attn, cache.q)
        if attn.compressor is not None:
            z = kernels.gemm(*quantize_fp8(x), cache.q[0]).reshape(batch, n, -1)
    else:
        z, qa, kv = qkv(attn, x, cache.q)
        z = z.reshape(batch, n, -1)
        kv = kv.reshape(batch, n, -1)
    q, k = Window.apply(
        qa.reshape(batch, n, 64, 512), kv, rope.cos_cache, rope.sin_cache
    )
    local = window_topk_idxs(128, batch, n, x.device)
    if not attn.ratio:
        o = Attend.apply(q, k, local, attn.attn_sink, attn.softmax_scale)
    else:
        if attn.compressor is not None:
            if attn.ratio == 2:
                latent, compressed = compress(attn, h, attn.freqs(n, x.device))
            else:
                lc = [kernels.CompressOne.apply(row, attn, rope) for row in h]
                latent, compressed = (torch.stack(v) for v in zip(*lc))
            result = [
                index_select(
                    h[i], z[i], latent[i], attn, cache.idx, rope, cfg, attn.ratio
                )
                for i in range(batch)
            ]
            ids, blocks, plane = (
                torch.stack(v) if v[0] is not None else None for v in zip(*result)
            )
            context = (compressed, ids, plane, blocks)
        elif attn.indexer is not None:
            compressed, _, plane, blocks = context
            with torch.no_grad():
                ids = torch.stack(
                    [
                        kernels.reindex(
                            h[i], z[i], cache.idx, rope, plane[i], blocks[i], False
                        )
                        for i in range(batch)
                    ]
                )
            context = (compressed, ids, plane, blocks)
        compressed, ids, _, _ = context
        o = Dual.apply(q, k, compressed, local, ids, attn.attn_sink, attn.softmax_scale)
    if layer < 20:
        y = FrozenOutput.apply(o, attn, rope, cache.out, "fp32")
    else:
        y = kernels.output(attn, o, rope, cache.out)
    return y.reshape(1, batch * n, d), context


def ffn(block, cfg, cache, h):
    from megatron.core import parallel_state as mpu

    x = h[0].contiguous()
    weights, ids = GateFunction.apply(x, cache.g, cache.b, cfg.route_scale)
    if block.attn.spec.original_layer < 20:
        shared = torch.stack([shared_part(x, w) for w in cache.shared])
    else:
        m = block.ffn.layer.shared_experts
        fc = m.linear_fc1
        w1, w3 = fc.weight.chunk(2)
        gateup = SimpleNamespace(
            w1=SimpleNamespace(weight=w1, lora=fc.lora_w1),
            w3=SimpleNamespace(weight=w3, lora=fc.lora_w3),
            w2=m.linear_fc2,
        )
        shared = torch.stack(kernels.train_shared(gateup, x, cache.shared))
    routed = route8(
        block.ffn, cache.expert, x, weights, ids, mpu.get_expert_model_parallel_group()
    )
    return (shared + routed).float().sum(0).bfloat16()[None]


def run(block, cfg, hashes, *args):
    previous = args[:5]
    context = args[5:]
    if not hasattr(block, "_kl_weights"):
        block._kl_weights = load(block)
        if block.ffn.ep_rank == 0:
            print("KL_STAGE_LOADED", block.attn.spec.original_layer, flush=True)
    cache = block._kl_weights
    r, p, *pending = previous
    if block.engram is not None:
        assert pending[0] is not None
        r = NativePost.apply(pending[0], r, pending[1], pending[2])
        r = engram(
            block.engram,
            r,
            hashes[:, :, block.engram.hash_index].flatten(0, 1).unsqueeze(0),
            ROOT,
            block.attn.spec.original_layer,
        )
        pending = []
    if not pending or pending[0] is None:
        primed = FrozenSeam.apply(block, "attn", r, p)
    else:
        primed = FrozenSeam.apply(block, "attn", r, p, *pending)
    r, z, p, b, c = primed
    o, context = attend(block, cfg, cache, z.reshape(*hashes.shape[:2], 5120), context)
    r, z, p, b, c = FrozenSeam.apply(block, "ffn", r, p, o, b, c)
    y = ffn(block, cfg, cache, z)
    return r, p, y, b, c, *context


class FinalNorm:
    def __init__(self, layer):
        self.weight, self.eps = layer.weight, layer.eps

    def __call__(self, x):
        return rmsnorm2d_fwd_(x, self.weight, self.eps, 5120)


def forward(stage, input_ids, stream, return_hidden, routes):
    assert (
        stage.pre_process
        and stage.post_process
        and stream is None
        and routes is None
        and return_hidden
    )
    assert len(stage.layers) == 40 and input_ids.ndim == 2 and input_ids.size(0) > 0
    batch, width = input_ids.shape
    assert batch * width <= 20480 and (not stage.training or batch * width <= 10240)
    kernels.cfg = stage.cfg
    from expert_cache import prepare

    prepare(stage, load)
    hashes = stage.hasher(input_ids)
    h = (
        stage.embed(input_ids)
        .reshape(1, batch * width, 5120)
        .unsqueeze(2)
        .repeat(1, 1, 4, 1)
    )
    pre = h.new_zeros(*h.shape[:2], 4, dtype=torch.float32)
    pre[..., 0] = 1.0
    state = (h, pre, None, None, None, None, None, None, None)
    for i, block in enumerate(stage.layers.values()):
        if i >= 20 and torch.is_grad_enabled():
            if i == 20 and not state[0].requires_grad:
                state = (state[0].detach().requires_grad_(True), *state[1:])
            state = checkpoint(
                run, block, stage.cfg, hashes, *state, use_reentrant=True
            )
        else:
            state = run(block, stage.cfg, hashes, *state)
    h = kernels.Collapse.apply(FinalNorm(stage.norm), *state[:5])
    return h.float().reshape(batch, width, 5120)
