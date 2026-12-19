# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The step kernel's draft-side and step-tail weights (``buffers``: WEIGHT), from the loaded target and DSpark models.

Each comes out in the layout the kernel reads:
- ``emb``: the full bf16 embedding ``[V][H]`` on every rank (the block state's anchor rows; the target's table is
  vocab-sharded, so it is gathered once), ``noise``: the noise token's row;
- ``hw``: this rank's LM head shard ``[V/tp][H]`` as the MXFP8 target head's tiles; ``hwd``: the same shard in BF16 for the
  draft head, in the order ``[V/16][H/32][2][16][16]``;
- ``mw1``: the Markov head's ``W1`` ``[V][R]`` whole, ``mw2``: this rank's ``W2`` rows ``[V/tp][R]``;
- ``mpw`` / ``mps`` / ``mnw``: stage 0's main_proj (FP8, checkpoint row order) / its 32 x 32 block scales / main_norm;
- ``wkv{j}`` / ``wks{j}`` / ``knw{j}``: stage j's KV projection rows of ``wqkv_a`` (FP8) / scales / kv_norm;
- ``final_nw`` / ``dfinal_nw``: the target's and the draft's final norm (the last layers' fronts' ``anw``).
"""

import torch
import torch.distributed as dist

from atom.models.deepseek_v41.mono.gfx1250.weights.planes import (
    checkpoint_weight,
)
from atom.mono.runtime.consensus import MonoUnsupported


def _gather_rows(shard: torch.Tensor, group, out: torch.Tensor) -> torch.Tensor:
    """A row-sharded tensor whole on every rank (the TP group's shards in rank order), into ``out``."""
    dist.all_gather_into_tensor(out, shard.contiguous(), group=group)
    return out


def _whole(reg, name, shard, rows, group):
    """``shard`` (a parameter) when it holds all ``rows``, else its all-gather, made through ``reg``."""
    if shard.shape[0] == rows:
        return shard.data
    out = torch.empty(
        (shard.shape[0] * dist.get_world_size(group), *shard.shape[1:]),
        dtype=shard.dtype,
        device=shard.device,
    )
    # (the module's _gather_rows looked up at each call: a test harness may replace it)
    return reg.derive(name, lambda s, out: _gather_rows(s, group, out), shard, out=out)


def _tile_head(w: torch.Tensor, out=None) -> torch.Tensor:
    """(h8) ``[V/tp][H]`` bf16 -> the MXFP8 head's uint8 ``[V/16][H/128 x 2112]``: per (16-row tile, 128-col step) 32 lanes x
    64 B FP8 E4M3 (lane l: row l % 16, the 16-col chunks (l // 16) * 16 + c * 32, c = 0..3) then 16 rows x 4 E8M0 codes
    (byte q: 32-col block q of the step). Codes as the device's e8m0_of: ceil(log2(max(amax, 1e-10) / 448)) + 127 in
    [1, 254]; values w * 2^(127 - code) clamped to +-448, round-to-nearest-even E4M3. Into ``out`` (uint8
    ``[V/16][H/128 x 2112]``) when given; every byte written."""
    v, h = w.shape
    nt, ns = v // 16, h // 128
    if out is None:
        out = torch.empty(nt, ns * 2112, dtype=torch.uint8, device=w.device)
    res = out
    out = out.view(nt, ns, 2112)
    for t0 in range(
        0, nt, 256
    ):  # (in tile chunks: the fp32 copy of a 331 MB shard at once is 662 MB)
        t1 = min(nt, t0 + 256)
        x = (
            w[t0 * 16 : t1 * 16].float().view(t1 - t0, 16, ns, 4, 32)
        )  # [tile][row][step][block][32]
        am = x.abs().amax(-1).clamp_min(1e-10) / 448.0  # [tile][row][step][block]
        m, e = torch.frexp(am)  # am = m 2^e, m in [0.5, 1)
        code = (e - (m == 0.5).to(e.dtype) + 127).clamp(1, 254)  # ceil(log2 am) + 127
        q = (
            (x * torch.exp2((127 - code).float()).unsqueeze(-1))
            .clamp(-448.0, 448.0)
            .to(torch.float8_e4m3fn)
        )
        q = q.view(torch.uint8).view(t1 - t0, 16, ns, 128)  # [tile][row][step][col]
        # lane l = hh * 16 + r: cols hh * 16 + c * 32 + (0..15), c = 0..3
        d = q.view(t1 - t0, 16, ns, 4, 2, 16).permute(
            0, 2, 4, 1, 3, 5
        )  # [tile][step][hh][row][c][16]
        out[t0:t1, :, :2048] = d.reshape(t1 - t0, ns, 2048)
        out[t0:t1, :, 2048:] = (
            code.to(torch.uint8).permute(0, 2, 1, 3).reshape(t1 - t0, ns, 64)
        )
    return res


def _tile_head_bf16(w: torch.Tensor, out=None) -> torch.Tensor:
    """(dhbf) ``[V/tp][H]`` bf16 -> the BF16 head kernel's ``[V/16][H/32][2][16][16]``: a 16-row vocab tile, its K in 32-col groups of two
    16-col halves, each 16 rows x 16 cols (lane l = half * 16 + row: 16 contiguous bf16). Into ``out`` when given; every element written.
    """
    v, h = w.shape
    nt = v // 16
    if out is None:
        out = torch.empty(nt, h // 32, 2, 16, 16, dtype=w.dtype, device=w.device)
    for t0 in range(0, nt, 256):  # (in tile chunks: no second copy of the whole shard)
        t1 = min(nt, t0 + 256)
        out[t0:t1] = (
            w[t0 * 16 : t1 * 16]
            .view(t1 - t0, 16, h // 32, 2, 16)
            .permute(0, 2, 3, 1, 4)
        )
    return out


def _kv_rows(attn, q_rank: int, head_dim: int, reg, name):
    """Stage ``attn``'s KV projection: rows ``q_rank .. q_rank + head_dim`` of ``wqkv_a`` and their block scales."""
    s = attn.wqkv_a.weight_scale.data.view(torch.uint8)
    if attn.wqkv_a.weight.shape[0] != q_rank + head_dim or q_rank % 32:
        raise MonoUnsupported(
            f"wqkv_a rows {attn.wqkv_a.weight.shape[0]} != q_rank {q_rank} + head_dim {head_dim}"
        )
    w = checkpoint_weight(attn.wqkv_a, reg, name)
    return w[q_rank:].contiguous(), s[q_rank // 32 :].contiguous()


def bind(target_base, draft, tp_group, reg) -> dict[str, torch.Tensor]:
    """The tensors by kernel name. ``target_base``: the V4.1 base model the draft shares its embedding and head with
    (``share_with_target``; its ``embed``, ``head``, ``norm``);
    ``draft``: the ``DeepseekV41DSpark`` (``mtp`` stages); ``tp_group``: the TP process group; ``reg``: the
    ``gfx1250.derived.Derived`` every copy is made through (rebuilt after a weight sync).
    """
    cfg = draft.config
    out = {}
    out["emb"] = _whole(reg, "emb", target_base.embed.weight, cfg.vocab_size, tp_group)
    out["noise"] = out["emb"][cfg.dspark_noise_token_id].contiguous()
    hw = target_base.head.weight
    v, h = hw.shape
    out["hw"] = reg.derive(
        "hw",
        _tile_head,
        hw,
        out=torch.empty(v // 16, h // 128 * 2112, dtype=torch.uint8, device=hw.device),
    )
    # (dhbf) the draft's head stays at the checkpoint's own precision (BF16); the target head (hw) is the MXFP8 one
    out["hwd"] = reg.derive(
        "hwd",
        _tile_head_bf16,
        hw,
        out=torch.empty(v // 16, h // 32, 2, 16, 16, dtype=hw.dtype, device=hw.device),
    )
    markov = draft.mtp[-1].markov_head
    out["mw1"] = _whole(reg, "mw1", markov.markov_w1.weight, cfg.vocab_size, tp_group)
    w2 = markov.markov_w2.weight.data
    vr = out["hw"].shape[0] * 16
    rank = dist.get_rank(tp_group)
    out["mw2"] = (
        w2[rank * vr : (rank + 1) * vr].contiguous()
        if w2.shape[0] == cfg.vocab_size
        else w2
    )
    first = draft.mtp[0]
    out["mpw"] = checkpoint_weight(first.main_proj, reg, "mtp.0.main_proj")
    out["mps"] = first.main_proj.weight_scale.data.view(torch.uint8)
    out["mnw"] = first.main_norm.weight.data
    for j, stage in enumerate(draft.mtp):
        out[f"wkv{j}"], out[f"wks{j}"] = _kv_rows(
            stage.attn, cfg.q_lora_rank, cfg.head_dim, reg, f"mtp.{j}.wqkv_a"
        )
        out[f"knw{j}"] = stage.attn.kv_norm.weight.data
    out["final_nw"] = target_base.norm.weight.data
    out["dfinal_nw"] = draft.mtp[-1].norm.weight.data
    return out
