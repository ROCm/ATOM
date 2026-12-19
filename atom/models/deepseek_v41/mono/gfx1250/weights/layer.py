# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The step kernel's per-layer weights (``buffers``: WEIGHT entries of a layer-table row, ``the step kernel`` LKEYS),
from a loaded V4.1 ``Block`` (target ``layers.i`` or draft ``mtp.j``), in the layout the kernel reads:

- attention (TP4 rank shard): ``wqkv`` [1792][5120] FP8 = ``wqkv_a`` (q_lora 1280 rows, then kv 512), ``wqb`` [8192][1280]
  = ``wq_b``, ``woa`` [2048][4096] = ``wo_a`` (2 groups x o_rank 1024), ``wob`` [5120][2048] = ``wo_b``, each in checkpoint
  row order (K contiguous) with its 32 x 32 block E8M0 scales ``*_s`` [rows/32][K/32]; ``qnw`` / ``kvnw`` the q / kv norm
  weights in f32; ``sink`` the 16 heads' attention sinks (f32);
- FFN front: ``fnh`` / ``fnl`` the mHC ``hc_ffn_fn`` (f32 [24][20480]) as bf16 hi / lo halves (fn = hi + lo), zero padded to
  128 x 5120; ``hsc`` / ``hbs`` its scale [3] / base [24] (f32); ``nw`` the ffn_norm weight (bf16); ``gate`` the router
  weight [384][5120] (bf16), ``gbias`` its score-correction bias (f32);
- ``a*``: the attention front that ENDS layer i, i.e. layer i + 1's ``hc_attn_*`` and ``attn_norm`` (the last layer of a
  segment: the model's final collapse + norm, only ``anw`` read: ``model.norm`` / the draft's ``norm``).
"""

import torch

from atom.models.deepseek_v41.mono.gfx1250.abi import dims as D
from atom.models.deepseek_v41.mono.gfx1250.weights.planes import (
    checkpoint_weight,
)
from atom.mono.runtime.consensus import MonoUnsupported

H = 5120
FN_ROWS = 128  # fnh / fnl: 32 x 4 rows of H (the hc fn's 24 x 4 H, zero padded)
ATTN_SHAPES = {  # name -> (rows, K): the rank shard the kernel reads
    "wqkv": (1792, 5120),
    "wqb": (D.HEADS * D.KV_DIM, 1280),  # TP4: 8192
    "woa": (
        D.GROUPS * D.O_RANK,
        8 * D.KV_DIM,
    ),  # TP4: 2048 x 4096 (a group: 8 heads x 512)
    "wob": (5120, D.GROUPS * D.O_RANK),  # TP4: 5120 x 2048
}
QKV_ROW = ATTN_SHAPES["wqkv"][0]  # q_lora 1280 + kv 512
ATTN_SRC = {"wqkv": "wqkv_a", "wqb": "wq_b", "woa": "wo_a", "wob": "wo_b"}


def hi_lo(fn: torch.Tensor, out=None) -> tuple[torch.Tensor, torch.Tensor]:
    """f32 -> (bf16 hi, bf16 lo), fn ~= hi + lo, flat and zero padded to FN_ROWS x H (into ``out`` when given)."""
    f = fn.detach().float().reshape(-1)
    if f.numel() > FN_ROWS * H:
        raise MonoUnsupported(f"hc fn {tuple(fn.shape)} > {FN_ROWS} x {H}")
    if out is None:
        out = (
            torch.empty(FN_ROWS * H, dtype=torch.bfloat16, device=f.device),
            torch.empty(FN_ROWS * H, dtype=torch.bfloat16, device=f.device),
        )
    hi, lo = out
    n = f.numel()
    hi[n:].zero_()
    lo[n:].zero_()
    hi[:n] = f.to(torch.bfloat16)
    lo[:n] = (f - hi[:n].float()).to(torch.bfloat16)
    return hi, lo


def _hi_lo(reg, name, fn):
    dev = fn.device
    return reg.derive(
        name,
        hi_lo,
        fn,
        out=tuple(
            torch.empty(FN_ROWS * H, dtype=torch.bfloat16, device=dev) for _ in range(2)
        ),
    )


def _cast(t, out):
    out.copy_(t.reshape(out.shape))
    return out


def as_dtype(reg, name, t, dtype):
    """``t`` (a parameter / buffer) as ``dtype``, contiguous: the tensor itself when it already is (read in place),
    else a converted copy made through ``reg`` (rebuilt after a weight sync)."""
    if t.dtype == dtype and t.is_contiguous():
        return t.data
    return reg.derive(
        name, _cast, t, out=torch.empty(tuple(t.shape), dtype=dtype, device=t.device)
    )


def _fold_gate(g, nw, out):
    """(rnf) the router's gate rows with the FFN rms norm weight folded in: bf16(gate * bf16(nw)) (the router scales by rstd)."""
    out.copy_((g.float() * nw.to(torch.bfloat16).float()[None, :]).to(torch.bfloat16))
    return out


def _pad_f32(t, out):
    n = t.numel()
    out[n:].zero_()
    out[:n].copy_(t.reshape(-1))
    return out


def _fp8_rows(linear, name, reg, tag):
    rows, k = ATTN_SHAPES[name]
    s = linear.weight_scale.data.view(torch.uint8)
    if tuple(linear.weight.shape) != (rows, k) or tuple(s.shape) != (
        rows // 32,
        k // 32,
    ):
        raise MonoUnsupported(
            f"{name}: weight {tuple(linear.weight.shape)} scale {tuple(s.shape)}, expected ({rows}, {k}) / ({rows // 32}, {k // 32})"
        )
    w = checkpoint_weight(linear, reg, f"{tag}.{name}")
    return w.contiguous(), s.contiguous()


def attention(block, reg, tag) -> dict[str, torch.Tensor]:
    attn = block.attn
    out = {}
    for name, src in ATTN_SRC.items():
        out[name], out[name + "_s"] = _fp8_rows(getattr(attn, src), name, reg, tag)
    # qnw padded to the whole qkv row (1792): attention' C epilogue loads qnw[col] for every column, the kv ones too,
    # before it selects (a page past 1280 floats may be unmapped -- a memory fault)
    qn = attn.q_norm.weight
    out["qnw"] = reg.derive(
        f"{tag}.qnw",
        _pad_f32,
        qn,
        out=torch.empty(QKV_ROW, dtype=torch.float32, device=qn.device),
    )
    out["kvnw"] = as_dtype(reg, f"{tag}.kvnw", attn.kv_norm.weight, torch.float32)
    out["sink"] = as_dtype(reg, f"{tag}.sink", attn.attn_sink, torch.float32)
    return out


def ffn_front(block, reg, tag) -> dict[str, torch.Tensor]:
    fnh, fnl = _hi_lo(reg, f"{tag}.fn", block.hc_ffn_fn)
    gate = block.ffn.gate
    f32, bf16 = torch.float32, torch.bfloat16
    return {
        "fnh": fnh,
        "fnl": fnl,
        "hsc": as_dtype(reg, f"{tag}.hsc", block.hc_ffn_scale, f32),
        "hbs": as_dtype(reg, f"{tag}.hbs", block.hc_ffn_base, f32),
        "nw": as_dtype(reg, f"{tag}.nw", block.ffn_norm.weight, bf16),
        "gate": as_dtype(reg, f"{tag}.gate", gate.weight, bf16),
        "gatef": reg.derive(
            f"{tag}.gatef",
            _fold_gate,
            gate.weight,
            block.ffn_norm.weight,
            out=torch.empty(
                tuple(gate.weight.shape), dtype=bf16, device=gate.weight.device
            ),
        ),
        "gbias": as_dtype(reg, f"{tag}.gbias", gate.e_score_correction_bias, f32),
    }


def attention_front(
    reg, tag, next_block=None, final_norm=None
) -> dict[str, torch.Tensor]:
    """The a* of the layer before ``next_block``; with ``final_norm`` (the segment's last layer): the final collapse, of
    which the kernel reads only the norm weight -- the mHC parts are given as zeros of the right size (constants).
    """
    f32, bf16 = torch.float32, torch.bfloat16
    if next_block is not None:
        afnh, afnl = _hi_lo(reg, f"{tag}.afn", next_block.hc_attn_fn)
        return {
            "afnh": afnh,
            "afnl": afnl,
            "ahsc": as_dtype(reg, f"{tag}.ahsc", next_block.hc_attn_scale, f32),
            "ahbs": as_dtype(reg, f"{tag}.ahbs", next_block.hc_attn_base, f32),
            "anw": as_dtype(reg, f"{tag}.anw", next_block.attn_norm.weight, bf16),
        }
    dev = final_norm.weight.device
    z = reg.const(f"{tag}.afn0", torch.zeros(FN_ROWS * H, dtype=bf16, device=dev))
    return {
        "afnh": z,
        "afnl": z,
        "ahsc": reg.const(f"{tag}.ahsc0", torch.zeros(3, dtype=f32, device=dev)),
        "ahbs": reg.const(f"{tag}.ahbs0", torch.zeros(24, dtype=f32, device=dev)),
        "anw": as_dtype(reg, f"{tag}.anw", final_norm.weight, bf16),
    }


def layer_row(
    block, reg, tag, next_block=None, final_norm=None
) -> dict[str, torch.Tensor]:
    """A layer-table row's weight tensors (the planes, rope tables, KV / indexer / compressor pointers are bound apart);
    every copy made through ``reg`` (``gfx1250.derived.Derived``), named ``tag``.*."""
    return {
        **attention(block, reg, tag),
        **ffn_front(block, reg, tag),
        **attention_front(reg, tag, next_block, final_norm),
    }
